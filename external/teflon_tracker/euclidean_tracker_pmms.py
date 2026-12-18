import numpy as np
from external.teflon_tracker.kalman_filter_collection_pmms import KalmanFilterCollection
from copy import deepcopy
from tqdm import tqdm
from functools import partial
import os
from scipy.sparse import coo_matrix

from external.lab_utils.lab_utils.assignment.linear_assignment_solvers import (
    build_sparse_dist_matrix,
    build_full_matching_sparse_dist_matrix,
    build_sparse_loglikelihood_matrix,
    solve_assignment_sparse_from_full_matrix,
)
from external.lab_utils.lab_utils.utils import sort_track_array_by_id_then_time
import multiprocessing as mp
mp.set_start_method('fork', force=True)


class Tracker:
    def __init__(
        self,
        n_spatial_dims: int,
        n_observed_features: int,

        transition_matrices: list,
        observation_matrices: list,
        transition_covariance_matrices: list,
        observation_covariance_matrices: list,
        list_states_initial_covariance: list,

        min_global_gating_distance: float = 0,
        max_global_gating_distance: float = None,
        search_radii_multiplier: float = 6,
        iterative_gate_estimation: bool = False,
        gating_covariance: str = "predicted",
        inject_learnt_innovation_as_Q: bool = False,

        n_samplings_trackability: int = 20,
        true_kalman_update: bool = False,
        multiprocessing: bool = False,
        progress_bars: bool = True,
        features_weights=None,
        new_kf_model_ind: int = 0,
        true_fusion_update: bool = False,
        full_pmms: bool = False,

        use_loglikelihood_distance: bool = False,
    ):
        """
        Parameters
        ----------
        n_spatial_dims : int
            number of spatial dimensions
        n_observed_features : int
            number of observed features (n_spatial_dims usually have to be part of the observed features)
        list_states_initial_covariance : list of numpy array of shape (n_states_features, n_states_features)
            initial covariance matrix for the states. There are as many covariance matrices
            in the list as there are concurrent models 
        min_global_gating_distance : float
            minimum gating distance, defaults to 0
        max_global_gating_distance : float
            maximum gating distance, defaults to None
        search_radii_multiplier : float
            multiplier to compute the online search radii from the covariances, defaults to 6
        iterative_gate_estimation : bool
            whether to use iterative gate estimation or not. If False, the search radii will be
            equal to 'max_global_gating_distance'.
        gating_covariance : str
            which gating covariance to use when 'iterative_gate_estimation' is set to True.
            'predicted' or 'learnt_innovation', defaults to 'predicted'
        estimate_trackability : bool
            whether to estimate trackability scores or not
        n_samplings_trackability : int
            number of samplings to estimate trackability scores
        true_kalman_update : bool
            when set to False (the default), after a track and an observation are matched,
            the state is forced to reinitialize onto the matched observation
        multiprocessing : bool
            whether to use multiprocessing or not to compute trackability scores
        progress_bars : bool
            whether to display progress bars or not
        features_weights : list
            weights for non-spatial features in the Trackmate cost matrix
        new_kf_model_ind : int
            index of the dynamical model assigned to new Kalman filters
        true_fusion_update : bool
            whether to perform the full fusion when updating the KFs after a
            first pass has already been done
        full_pmms : bool
            determines whether linking info is used only for initialization or also for fusion
            (i.e a state from the previous pass can be reinjected at any time if its likeloghood is higher)
        use_loglikelihood_distance : bool
            whether to use the pairing loglikelihood as a distance in the cost matrix
            computation
        """

        self.n_spatial_dims = n_spatial_dims
        self.n_observed_features = n_observed_features
        self.n_models = len(transition_matrices)
        
        self.transition_matrices = transition_matrices
        self.observation_matrices = observation_matrices
        self.transition_covariance_matrices = transition_covariance_matrices
        self.observation_covariance_matrices = observation_covariance_matrices
        self.list_states_initial_covariance = list_states_initial_covariance

        self.min_global_gating_distance = min_global_gating_distance
        self.max_global_gating_distance = max_global_gating_distance

        self.search_radii_multiplier = search_radii_multiplier


        self.iterative_gate_estimation = iterative_gate_estimation
        self.gating_covariance = gating_covariance
        self.inject_learnt_innovation_as_Q = inject_learnt_innovation_as_Q


        self.n_samplings_trackability = n_samplings_trackability

        self.true_kalman_update = true_kalman_update
        self.multiprocessing = multiprocessing
        self.progress_bars = progress_bars

        if features_weights is not None:
            self.features_weights = np.array(features_weights).reshape(1, -1)
        else:
            self.features_weights = None

        self.new_kf_model_ind = new_kf_model_ind

        self.true_fusion_update = true_fusion_update
        self.full_pmms = full_pmms

        self.use_loglikelihood_distance = use_loglikelihood_distance

    def track_debug(
        self,
        observations,
        estimate_trackability: bool = False,
        output_in_napari_format: bool = False,
    ):

        # forward
        tracks1, linking_infos1, _ = self.__one_way_filtering(observations)
        # backward
        tracks2, linking_infos2, _ = self.__one_way_filtering(
            observations[::-1],
            linking_infos=linking_infos1[::-1],
        )
        # forward
        tracks3, linking_infos3, frames_trackability_scores = self.__one_way_filtering(
            observations,
            linking_infos=linking_infos2[::-1],
            estimate_trackability=estimate_trackability,
        )

        tracks1, sorting_indices1 = sort_track_array_by_id_then_time(tracks1, return_indices=True)
        tracks2, sorting_indices2 = sort_track_array_by_id_then_time(tracks2, return_indices=True)
        tracks3, sorting_indices3 = sort_track_array_by_id_then_time(tracks3, return_indices=True)

        tracking_infos1 = {
            "linking_infos": linking_infos1,
            "tracks_sorting_indices": sorting_indices1,
        }
        models_indices1 = [[self.new_kf_model_ind]*len(observations[0])]
        models_indices1 += [info["best_models_indices"] for info in linking_infos1]
        models_indices1 = np.concatenate(models_indices1)
        models_indices1 = models_indices1[sorting_indices1]
        tracking_infos1["properties"] = {"models_indices": models_indices1}

        tracking_infos2 = {
            "linking_infos": linking_infos2,
            "tracks_sorting_indices": sorting_indices2,
        }
        models_indices2 = [[self.new_kf_model_ind]*len(observations[0])]
        models_indices2 += [info["best_models_indices"] for info in linking_infos2]
        models_indices2 = np.concatenate(models_indices2)
        models_indices2 = models_indices2[sorting_indices2]
        tracking_infos2["properties"] = {"models_indices": models_indices2}

        tracking_infos3 = {
            "linking_infos": linking_infos3,
            "tracks_sorting_indices": sorting_indices3,
        }
        models_indices3 = [[self.new_kf_model_ind]*len(observations[0])]
        models_indices3 += [info["best_models_indices"] for info in linking_infos3]
        models_indices3 = np.concatenate(models_indices3)
        models_indices3 = models_indices3[sorting_indices3]
        tracking_infos3["properties"] = {"models_indices": models_indices3}

        if output_in_napari_format:
            tracks1 = tracks1[:, : 2 + self.n_spatial_dims]
            tracks2 = tracks2[:, : 2 + self.n_spatial_dims]
            tracks3 = tracks3[:, : 2 + self.n_spatial_dims]

        return tracks1, tracks2, tracks3, tracking_infos1, tracking_infos2, tracking_infos3

    def track(
        self,
        observations,
        forward_backward: bool = False,
        estimate_trackability: bool = False,
        output_in_napari_format: bool = False,
        return_tracking_infos: bool = False,
        add_properties: bool = False,
    ):
        """
        Parameters
        ----------
        observations : list of numpy arrays
            list of observations, each of shape (n_observations_at_t, n_observed_features)
        forward_backward : bool
            whether to perform a forward-backward pass or not
        estimate_trackability : bool
            whether to estimate trackability scores or not
        output_in_napari_format : bool
            whether to output the tracks in napari-compatible format or not. This will remove tracks 
            of duration < 2.
        return_tracking_infos : bool
            whether to return tracking infos or not
        add_properties : bool
            whether to add a few interesting napari-formatted properties to the tracking infos
        """

        if forward_backward:
            # forward
            _, linking_infos, _ = self.__one_way_filtering(observations)
            # backward
            _, linking_infos, _ = self.__one_way_filtering(
                observations[::-1],
                linking_infos=linking_infos[::-1]
            )
            # forward
            tracks, linking_infos, frames_trackability_scores = self.__one_way_filtering(
                observations,
                linking_infos=linking_infos[::-1],
                estimate_trackability=estimate_trackability
            )
        else:
            tracks, linking_infos, frames_trackability_scores = self.__one_way_filtering(
                observations,
                estimate_trackability=estimate_trackability,
            )

        tracks, sorting_indices = sort_track_array_by_id_then_time(tracks, return_indices=True)

        if output_in_napari_format:
            tracks = tracks[:, : 2 + self.n_spatial_dims]

            # filter out tracks with less than 2 points
            tracks_ids, counts = np.unique(tracks[:, 0], return_counts=True)

            mask_tracks = np.isin(tracks[:, 0], tracks_ids[counts > 1])

            tracks = tracks[mask_tracks]
            sorting_indices = sorting_indices[mask_tracks]


        if return_tracking_infos:
            tracking_infos = {
                "linking_infos": linking_infos,
                "tracks_sorting_indices": sorting_indices,
            }
            if add_properties:
                models_indices = [[self.new_kf_model_ind]*len(observations[0])]
                models_indices += [info["best_models_indices"] for info in linking_infos]
                models_indices = np.concatenate(models_indices)

                models_indices = models_indices[sorting_indices]
                tracking_infos["properties"] = {"models_indices": models_indices}


        if return_tracking_infos and estimate_trackability:
            return tracks, tracking_infos, frames_trackability_scores
        elif return_tracking_infos:
            return tracks, tracking_infos
        elif estimate_trackability:
            return tracks, frames_trackability_scores

        return tracks

    def __one_way_filtering(
        self,
        observations,
        linking_infos=None,
        estimate_trackability: bool = False
    ):
        
        # each element of the list correspond to a different Bayesian model,
        # e.g the first one correspond to brownian dynamics and the second
        # directed dynamics
        list_kalman_filters = [
            KalmanFilterCollection(
                transition_matrix=self.transition_matrices[index_model],
                observation_matrix=self.observation_matrices[index_model],
                transition_covariance=self.transition_covariance_matrices[index_model],
                observation_covariance=self.observation_covariance_matrices[index_model],
                n_spatial_dims=self.n_spatial_dims,
                true_kalman_update=self.true_kalman_update,
                iterative_gate_estimation=self.iterative_gate_estimation,
                gating_covariance=self.gating_covariance,
                min_global_gating_distance=self.min_global_gating_distance,
                max_global_gating_distance=self.max_global_gating_distance,
                search_radii_multiplier=self.search_radii_multiplier,
                inject_learnt_innovation_as_Q=self.inject_learnt_innovation_as_Q,
        ) for index_model in range(self.n_models)
        ]

        if self.use_loglikelihood_distance:
            cost_matrix_function = cost_matrix_using_loglikelihood_distance
        else:
            cost_matrix_function = partial(
                cost_matrix_using_distances_and_TMpenalties,
                n_spatial_dims=self.n_spatial_dims,
                n_observed_features=self.n_observed_features,
                nonspatial_features_weights=self.features_weights,
            )

        if linking_infos is None:
            linking_infos = [None] * len(observations)
        else:
            linking_infos = [linking_infos[0]] + linking_infos

        frames_trackability_scores = []

        iterable = enumerate(zip(observations, linking_infos))
        iterable = (
            tqdm(iterable, total=len(observations)) if self.progress_bars else iterable
        )

        ### INITIALIZATION
        new_linking_infos = []
        tracks = np.zeros((0, 2 + self.n_observed_features))
        
        list_predicted_states_at_t = [[] for _ in list_kalman_filters]
        #! IMPLIES THAT THE BROWNIAN MODEL IS ALWAYS THE FIRST ONE
        best_models_indices = np.array([], dtype=np.uint8)
        true_best_models_indices = np.array([], dtype=np.uint8)

        sparse_cost_matrix = None
        ###


        for frame_index, (observations_at_t, frame_linking_infos) in iterable:
            # * TRACKING BETWEEN frame_index-1 AND frame_index

            list_kalman_filters_prev_frame = deepcopy(list_kalman_filters)
            best_models_indices_prev_frame = true_best_models_indices.copy()
            observations_at_t = np.array(observations_at_t)

            ### EXTRACTING INFO FROM PREVIOUS PASS IF AVAILABLE
            if frame_linking_infos is not None:
                prev_list_kalman_filters_prev_frame = frame_linking_infos["list_kalman_filters_prev_frame"]
                prev_list_kalman_filters = frame_linking_infos["list_kalman_filters"]

                prev_inds_pred = frame_linking_infos["inds_pred"]
                prev_inds_obs = frame_linking_infos["inds_obs"]

                prev_best_models_indices = frame_linking_infos["best_models_indices"]
                prev_best_models_indices_prev_frame = frame_linking_infos["best_models_indices_prev_frame"]

                prev_cost_matrix = frame_linking_infos["sparse_cost_matrix"]
                if len(frame_linking_infos["linking_costs"]) > 0:
                    prev_max_linking_costs = np.max(frame_linking_infos["linking_costs"])
                else:
                    prev_max_linking_costs = None
            else:
                prev_max_linking_costs = None

            ###

            ### PREDICTION
            predictions = [kfs.predict() for kfs in list_kalman_filters]
            list_predicted_states_at_t, list_predicted_covs_at_t = zip(*predictions)
            ###
            
            ### LINKING
            if len(list_predicted_states_at_t[0]) == 0 or len(observations_at_t) == 0:
                # no current states or no observations
                inds_pred = np.array([], dtype=int)
                inds_obs = np.array([], dtype=int)
                inds_disappearances = np.arange(len(list_predicted_states_at_t[0]))
                inds_appearances = np.arange(len(observations_at_t))

                linking_costs = None

            else:
                list_search_radii = [kfs.search_radii for kfs in list_kalman_filters]

                list_sparse_cost_matrices = compute_models_cost_matrices(
                    list_predicted_states=list_predicted_states_at_t,
                    observations_data=observations_at_t,
                    list_search_radii=list_search_radii,
                    cost_matrix_function=cost_matrix_function,
                    list_covariance_matrices=list_predicted_covs_at_t,
                )

                if frame_linking_infos is None:
                    # for starting KFs, give priority to model 'new_kf_model_ind' 
                    # (e.g. brownian) to start
                    list_sparse_cost_matrices = assign_model_to_new_kfs(
                        list_sparse_cost_matrices, self.new_kf_model_ind,
                        kf_is_starting_mask
                    )
                elif self.full_pmms:
                    #! Transpose to take time reversal into account
                    list_sparse_cost_matrices.append(prev_cost_matrix.T)

                sparse_cost_matrix, best_models_matrix = mix_models_cost_matrices(
                    list_sparse_cost_matrices
                )


                # add dummy hypotheses for appearances and disappearances
                full_matching_cost_matrix = build_full_matching_sparse_dist_matrix(
                    sparse_cost_matrix,
                    prev_max_linking_costs,
                )

                (inds_obs, inds_pred, inds_appearances, inds_disappearances), linking_costs = (
                    solve_assignment_sparse_from_full_matrix(
                        full_matching_cost_matrix.T, # transpose for results ordered like observations
                        initial_shape=(
                            observations_at_t.shape[0],
                            list_predicted_states_at_t[0].shape[0],
                        ),
                    )
                )
                

                # 'best_models_indices' is ordered like observations
                best_models_indices = best_models_matrix.tocsr()[(inds_pred, inds_obs)].A.flatten()

                # Matching indices to transform complete t+1 obs-ordered list in matched t obs-ordered list
                indices_ordering_complete_tp1_obs_like_matched_t_obs = inds_obs[np.argsort(inds_pred)]
                # Matching indices to transform matched t+1 obs-ordered list in matched t obs-ordered list
                indices_ordering_matched_tp1_obs_like_matched_t_obs = np.argsort(inds_pred)
                # Matching indices to transform matched t obs-ordered list in matched t+1 obs-ordered list
                indices_ordering_matched_t_obs_like_matched_tp1_obs = np.argsort(
                    indices_ordering_matched_tp1_obs_like_matched_t_obs
                )
                # Matching indices to transform matched t obs-ordered list in matched t+1 obs-ordered list
                indices_ordering_complete_t_obs_like_matched_tp1_obs = inds_pred.copy()


                if estimate_trackability:
                    if self.full_pmms:
                        raise NotImplementedError("Trackability estimation not implemented for full PMMS")
                    
                    mhle_dict_results = self.__estimate_trackability_scores(
                        list_predicted_states=list_predicted_states_at_t,
                        list_predicted_covs=list_predicted_covs_at_t,
                        observations_data=observations_at_t,
                        inds_pred=inds_pred,
                        inds_obs=inds_obs,
                        inds_disappearances=inds_disappearances,
                        inds_appearances=inds_appearances,
                        cost_matrix_function=cost_matrix_function,
                        list_search_radii=list_search_radii,
                        n_samplings_trackability=self.n_samplings_trackability,
                        prev_max_linking_costs=prev_max_linking_costs,
                    )

                    # after being matched to the reference the results are ordered like the predictions
                    # (first part) and like the observations (second part)
                    trackability_scores_full_penalized = mhle_dict_results["trackability_scores_full_penalized"].copy()
                    N_pred = len(inds_pred)+len(inds_disappearances)
                    reference_matching = mhle_dict_results['reference_matching']
                    if reference_matching is None:
                        trackability_scores_full_pen_likelihoods = 0
                        trackability_scores_pen_likelihoods = 0
                        trackability_scores_app_dis_pen_likelihoods = 0
                    else:
                        second_part = trackability_scores_full_penalized[N_pred:]
                        second_part[reference_matching[N_pred:] == -1] *= linking_costs
                        first_part = trackability_scores_full_penalized[:N_pred]
                        first_part[reference_matching[:N_pred] != -1] *= linking_costs[
                            indices_ordering_matched_tp1_obs_like_matched_t_obs
                        ]
                        trackability_scores_full_pen_likelihoods = np.concatenate((first_part, second_part))
                        trackability_scores_pen_likelihoods = trackability_scores_full_pen_likelihoods[
                            reference_matching != -1
                        ]

                        mask_app_dis = np.zeros(len(reference_matching), dtype=bool)
                        mask_app_dis[:N_pred][reference_matching[:N_pred] == -1] = True
                        mask_app_dis[N_pred:][reference_matching[N_pred:] != -1] = True

                        trackability_scores_app_dis_pen_likelihoods = trackability_scores_full_pen_likelihoods[
                            ~mask_app_dis
                        ]


                    frames_trackability_scores.append(
                        [
                            np.mean(mhle_dict_results["trackability_scores"]), 
                            np.mean(mhle_dict_results["trackability_scores_full"]),
                            np.mean(mhle_dict_results["trackability_scores_app_dis"]),
                            np.mean(mhle_dict_results["trackability_scores_penalized"]), 
                            np.mean(mhle_dict_results["trackability_scores_full_penalized"]),
                            np.mean(mhle_dict_results["trackability_scores_app_dis_penalized"]),
                            np.mean(trackability_scores_pen_likelihoods),
                            np.mean(trackability_scores_full_pen_likelihoods),
                            np.mean(trackability_scores_app_dis_pen_likelihoods),
                        ]
                    )
            ###

            ### MANAGING BEST MODELS INDICES
            # 'true_best_models_indices' will be used later. In future passes, 'best_models_indices'
            # can have values that are superior to the number of models, which represents the case
            # where the best model is the one from the previous pass. 'true_best_models_indices' replaces
            # these values by the true model index from the previous pass
            true_best_models_indices = best_models_indices.copy()

            if frame_linking_infos is not None and frame_index > 0:
                matched_to_previous_pass_mask = true_best_models_indices >= self.n_models

                prev_best_models_indices_matched = prev_best_models_indices[
                    indices_ordering_complete_t_obs_like_matched_tp1_obs
                ]
                # the 'np.any' is here to avoid an error when no matching has been done
                if np.any(matched_to_previous_pass_mask):
                    true_best_models_indices[matched_to_previous_pass_mask] = prev_best_models_indices_matched[matched_to_previous_pass_mask]                 
            ###

            ### MANAGING DISAPPEARANCES BY PERMUTING KFS SO THAT THEY ARE ORDERED LIKE THE OBSERVATIONS
            n_disappearances = len(inds_disappearances)
            n_matches = len(inds_obs)

            if n_disappearances > 0 or n_matches > 0:
                for kfs in list_kalman_filters:
                    # this step both permutes the KFs and removes disappearances
                    # (because inds_pred has a cardinal smaller than the number 
                    # of states)
                    kfs.permute(indices_ordering_complete_t_obs_like_matched_tp1_obs)

                best_models_indices_prev_frame_ordered_like_current_matched = best_models_indices_prev_frame[
                    indices_ordering_complete_t_obs_like_matched_tp1_obs
                ]
            ###

            ### MANAGING MATCHES
            if n_matches == 0:
                matched_observations = np.zeros((0, self.n_observed_features))
            else:
                matched_observations = observations_at_t[inds_obs]

                if frame_linking_infos is None or not self.full_pmms:

                    # Check for equation (3.7) in the PMMS paper
                    #* Note that 'true_best_models_indices' is ordered like matched
                    #* observations by construction
                    #* Note that 'best_models_indices_prev_frame_ordered_like_current_matched' has just
                    #* been reordered (see above) to match the order of the 
                    #* matched observations
                    new_model_matches_model_prev_frame_mask = (
                        true_best_models_indices == best_models_indices_prev_frame_ordered_like_current_matched
                    )

                    for i_model, kfs in enumerate(list_kalman_filters):


                        is_best_model_mask = (true_best_models_indices == i_model)
                        gate_estimation_update_mask = np.logical_and(
                            new_model_matches_model_prev_frame_mask, is_best_model_mask
                        )

                        kfs.update(
                            new_observations_masked=matched_observations[new_model_matches_model_prev_frame_mask], 
                            update_mask=new_model_matches_model_prev_frame_mask,
                            gate_estimation_update_mask=gate_estimation_update_mask
                        )

                        if i_model == 0: #! IMPLIES THAT THE BROWNIAN MODEL IS ALWAYS THE FIRST ONE
                            gate_estimation_reset_mask = np.logical_and(
                                ~new_model_matches_model_prev_frame_mask, true_best_models_indices == 0
                            )
                        else:
                            gate_estimation_reset_mask = np.zeros(n_matches, dtype=bool)

                        reset_mask = ~new_model_matches_model_prev_frame_mask

                        n_resets = np.sum(reset_mask)

                        states_to_be_resetted = kfs.states[reset_mask]

                        new_states = states_to_be_resetted.copy()
                        new_states[:, :self.n_observed_features] = matched_observations[reset_mask]

                        new_states_covariance = self.list_states_initial_covariance[i_model]
                        new_states_covariances = np.repeat(
                            new_states_covariance[None, ...], n_resets, axis=0
                        )

                        kfs.reset(
                            new_states=new_states,
                            new_states_covariances=new_states_covariances,
                            reset_mask=reset_mask,
                            gate_estimation_reset_mask=gate_estimation_reset_mask
                        )

                # if information is available from previous pass, use it
                # to correct the states and covariances using fusion
                else:
                    ### Check for equation (3.7) in the PMMS paper
                    new_model_matches_model_prev_frame_mask = (
                        best_models_indices == best_models_indices_prev_frame_ordered_like_current_matched
                    )
                    ###


                    normal_update_mask = new_model_matches_model_prev_frame_mask
                    reset_mask = ~normal_update_mask


                    for i_model, kfs in enumerate(list_kalman_filters):
                        #! TODO: Should it be 'true_best_models_indices' or 'best_models_indices'?
                        is_best_model_mask = (best_models_indices == i_model)
                        gate_estimation_update_mask = np.logical_and(
                            normal_update_mask, is_best_model_mask
                        )

                        kfs.update(
                            new_observations_masked=matched_observations[normal_update_mask], 
                            update_mask=normal_update_mask,
                            gate_estimation_update_mask=gate_estimation_update_mask
                        )

                        # KF in the previous pass
                        prev_kfs = prev_list_kalman_filters_prev_frame[i_model]

                        if self.true_fusion_update:
                            #! TODO: investigate if size mismatch is solved
                            current_kfs_states = kfs.states[normal_update_mask]
                            current_kfs_cov = kfs.states_covariances[normal_update_mask]

                            prev_kfs_states = prev_kfs.states[inds_obs][normal_update_mask]
                            prev_kfs_cov = prev_kfs.states_covariances[inds_obs][normal_update_mask]
                            # invert time derivatives in case of "directed" models
                            # (as a reminder, the n_observed_features first features are e.g the positions
                            # and the rest is e.g the velocities)
                            #! DOES NOT WORK ANYMORE IF ACCELERATIONS ARE ADDED
                            prev_kfs_states[:, self.n_observed_features :] *= -1

                            # Covariances fusion
                            P1_inv = np.linalg.inv(prev_kfs_cov)
                            P2_inv = np.linalg.inv(current_kfs_cov)
                            P = np.linalg.pinv(P1_inv + P2_inv, hermitian=True)

                            #! TODO: not sure about the 'inds_obs' here
                            kfs.states_covariances[inds_obs] = P

                            # States fusion
                            first_term = np.einsum("lij,lj->li", P1_inv, prev_kfs_states)
                            second_term = np.einsum("lij,lj->li", P2_inv, current_kfs_states)

                            #! TODO: not sure about the 'inds_obs' here
                            kfs.states[inds_obs] = np.einsum(
                                "lij,lj->li", P, first_term + second_term
                            ) 

                        # Gates will be reset with the values of the previous pass
                        gate_estimation_reset_mask = reset_mask

                        #! TODO: investigate if size mismatch is solved
                        new_states = prev_kfs.states[inds_obs][reset_mask]
                        # invert time derivatives in case of "directed" models
                        # (as a reminder, the n_observed_features first features are e.g the positions
                        # and the rest is e.g the velocities)
                        #! DOES NOT WORK ANYMORE IF ACCELERATIONS ARE ADDED
                        new_states[:, self.n_observed_features :] *= -1

                        new_states_covariances = prev_kfs.states_covariances[inds_obs][reset_mask]
                        prev_n_m_M = None

                        if self.iterative_gate_estimation:
                            new_n = prev_kfs.n_counts[inds_obs][reset_mask]
                            new_m = prev_kfs.m[inds_obs][reset_mask]
                            new_M = prev_kfs.M[inds_obs][reset_mask]

                            prev_n_m_M = (new_n, new_m, new_M)

                        kfs.reset(
                            new_states=new_states,
                            new_states_covariances=new_states_covariances,
                            reset_mask=reset_mask,
                            gate_estimation_reset_mask=gate_estimation_reset_mask,
                            prev_n_m_M=prev_n_m_M
                        )
            ###

            ### MANAGING APPEARANCES
            n_appearances = len(inds_appearances)

            if n_appearances > 0:
                new_observations = observations_at_t[inds_appearances]
                n_new_obs = len(new_observations)

                for i_model, kfs in enumerate(list_kalman_filters):

                    prev_n_m_M = None

                    if frame_linking_infos is None:

                        new_states = np.zeros((n_new_obs, kfs.n_states_features))
                        new_states[:, :self.n_observed_features] = new_observations

                        new_states_covariance = self.list_states_initial_covariance[i_model]

                        new_states_covariances = np.repeat(
                            new_states_covariance[None, ...],
                            n_new_obs,
                            axis=0
                        )

                    else:
                        # KF in the previous pass
                        if frame_index == 0:
                            prev_kfs = prev_list_kalman_filters[i_model]
                        else:
                            prev_kfs = prev_list_kalman_filters_prev_frame[i_model]

                        # TODO!: probable size mismatch
                        #* DONE -> find the appropriate mask 
                        #* might need to define a "indices_ordering_prev_kfs_like_matched_kfs" for appearances
                        new_states = prev_kfs.states[inds_appearances]
                        # invert time derivatives in case of "directed" models
                        # (as a reminder, the n_observed_features first features are e.g the positions
                        # and the rest is e.g the velocities)
                        #! DOES NOT WORK ANYMORE IF ACCELERATIONS ARE ADDED
                        new_states[:, self.n_observed_features :] *= -1

                        new_states_covariances = prev_kfs.states_covariances[inds_appearances]

                        if self.iterative_gate_estimation:
                            new_n = (prev_kfs.n_counts[inds_appearances])
                            new_m = prev_kfs.m[inds_appearances]
                            new_M = prev_kfs.M[inds_appearances]

                            prev_n_m_M = (new_n, new_m, new_M)

                    kfs.augment_collection(
                        insertion_indices_in_augmented_collection=inds_appearances,
                        new_states=new_states,
                        new_states_covariances=new_states_covariances,
                        prev_n_m_M=prev_n_m_M
                    )

            
            if frame_linking_infos is None:
                new_best_models_indices = np.full(n_appearances, self.new_kf_model_ind, dtype=np.uint8)
            elif frame_index > 0:
                new_best_models_indices = prev_best_models_indices_prev_frame[inds_appearances]
            else:
                new_best_models_indices = prev_best_models_indices[inds_appearances]
            
            shifted_insertion_indices = inds_appearances - np.arange(n_appearances)
            true_best_models_indices = np.insert(
                true_best_models_indices, 
                shifted_insertion_indices, 
                new_best_models_indices
            )
            ###

            ### UPDATING TRACKS LIST
            uniques_kfs_ids = list_kalman_filters[0].unique_ids

            tracks_new = np.hstack(
                (
                    uniques_kfs_ids.reshape(-1, 1),
                    np.full((len(uniques_kfs_ids), 1), frame_index),
                    observations_at_t,
                )
            )
            #* Tracks will be sorted by id then time later
            tracks = np.vstack((tracks, tracks_new))
            ###
            ### UPDATING LINKING INFOS
            if frame_index > 0:
                new_frame_linking_infos = {
                    "inds_pred": inds_pred,
                    "inds_obs": inds_obs,
                    "inds_disappearances": inds_disappearances,
                    "inds_appearances": inds_appearances,

                    "sparse_cost_matrix": sparse_cost_matrix,
                    "linking_costs": linking_costs,

                    "best_models_indices_prev_frame": best_models_indices_prev_frame,
                    "best_models_indices": true_best_models_indices,

                    "list_kalman_filters_prev_frame": list_kalman_filters_prev_frame,
                    "list_kalman_filters": deepcopy(list_kalman_filters),
                }

                new_linking_infos.append(new_frame_linking_infos)
            ###

            ### UPDATING STARTING-KFS MASK
            kf_is_starting_mask = np.zeros(n_matches, dtype=bool)
            shifted_insertion_indices = inds_appearances - np.arange(n_appearances)
            kf_is_starting_mask = np.insert(
                kf_is_starting_mask, 
                shifted_insertion_indices, 
                True
            )
            ###

        return tracks, new_linking_infos, frames_trackability_scores


    def __estimate_trackability_scores(
        self,
        list_predicted_states,
        list_predicted_covs,
        observations_data,
        inds_pred,
        inds_obs,
        inds_disappearances,
        inds_appearances,
        cost_matrix_function,
        list_search_radii,
        n_samplings_trackability,
        prev_max_linking_costs,
    ):
        """
        #! THIS VERSION (WHICH MATCHES THE ORIGINAL UTRACK VERSION) CONSIDERS
        #! ASSIGNMENTS WITH SAME/DIFFERENT INDICES, AND APPEARANCES BUT NOT DISAPPEARANCES
        """

        # if there are no matches in the reference linking
        if len(inds_pred) == 0:
            trackability_scores_full = np.full(
                len(inds_disappearances)+len(inds_appearances), np.nan
            )
            trackability_scores = np.full(len(inds_appearances), np.nan)
            trackability_scores_app_dis = np.full(
                len(inds_disappearances)+len(inds_appearances), np.nan
            )
            trackability_scores_full_penalized = np.full(
                len(inds_disappearances)+len(inds_appearances), np.nan
            )
            trackability_scores_penalized = np.full(len(inds_appearances), np.nan)
            trackability_scores_app_dis_penalized = np.full(
                len(inds_disappearances)+len(inds_appearances), np.nan
            )
            mc_matchings = None
            mc_samples = None
            reference_matching = None
        else:

            # Precompute samples of objects states
            #? Would it be faster to sample at once from a unitary normal distribution and then 
            #? multiply/add by the covariance matrix/mean vector ? 
            #* -> Cholesky decomposition has to be done on the covariances
            list_all_predicted_states_mc = []

            for predicted_states, predicted_covs in zip(list_predicted_states, list_predicted_covs):
                iterable = zip(predicted_states, predicted_covs)

                # here, the multiprocessing iteration is done over the states, not the samplings
                # so there is no issue of common seeding when multiprocessing is used
                if self.multiprocessing:
                    func_sampling = partial(
                        sample_multivariate_normal, n_samples=n_samplings_trackability
                    )

                    max_workers = min(os.cpu_count() - 1, n_samplings_trackability)
                    length = len(predicted_states)
                    chunksize = int(np.ceil(length / (3*max_workers)))
                    with mp.Pool(max_workers) as pool:
                        all_predicted_states_mc = np.array(
                            list(pool.imap(func_sampling, iterable, chunksize=chunksize))
                        )
                else:
                    all_predicted_states_mc = np.array(
                        [sample_multivariate_normal(mean_cov, n_samplings_trackability) for mean_cov in iterable]
                    )
                
                # all_predicted_states_mc has shape (n_states, n_samplings_trackability, dim_state)
                all_predicted_states_mc = np.swapaxes(all_predicted_states_mc, 0, 1)
                # all_predicted_states_mc has shape (n_samplings_trackability, n_states, dim_state)

                list_all_predicted_states_mc.append(all_predicted_states_mc)
            
            # Compute encoding of reference matching
            reference_matching = reorder_matching_result_for_comparison(
                inds_pred, inds_obs, inds_disappearances, inds_appearances
            )

        
            if self.multiprocessing:
                func_parallel = partial(
                    trackability_rematching,
                    observations_data=observations_data,
                    cost_matrix_function=cost_matrix_function,
                    list_search_radii=list_search_radii,
                    prev_max_linking_costs=prev_max_linking_costs,
                )

                with mp.Pool(max_workers) as pool:
                    sampling_results = list(pool.imap(func_parallel, zip(*list_all_predicted_states_mc), chunksize=1))
            else:
                sampling_results = []
                iterable = (
                    tqdm(zip(*list_all_predicted_states_mc), leave=False, total=n_samplings_trackability)
                    if self.progress_bars
                    else zip(*list_all_predicted_states_mc)
                )

                for list_predicted_states_mc in iterable:
                    result = trackability_rematching(
                        list_predicted_states_mc=list_predicted_states_mc,
                        list_covariance_matrices=list_predicted_covs,
                        observations_data=observations_data,
                        cost_matrix_function=cost_matrix_function,
                        list_search_radii=list_search_radii,
                        prev_max_linking_costs=prev_max_linking_costs,
                    )

                    sampling_results.append(result)

            mc_matchings = np.array(sampling_results)
            mc_samples = list_all_predicted_states_mc

            # check for each resampled matching if it is equal to the reference matching
            assignment_comparisons = np.equal(reference_matching.reshape(1, -1), mc_matchings)

            N_pred = len(inds_pred) + len(inds_disappearances)
            # used to compute the penalization on appearances and disappearances
            app_dis_mask = np.zeros(len(reference_matching), dtype=bool)
            app_dis_mask[:N_pred][reference_matching[:N_pred] == -1] = True
            app_dis_mask[N_pred:][reference_matching[N_pred:] != -1] = True

            # This is a definition of the trackability that takes into account 
            # the full matching encoding (including disappearances and appearances 
            # and dummy hypotheses)
            trackability_scores_full = np.mean(assignment_comparisons, axis=0)
            
            # ... with penalization
            trackability_scores_full_penalized = trackability_scores_full.copy()
            trackability_scores_full_penalized[app_dis_mask] = 0

            # This is the trackability score as the original utrack paper defines it
            # i.e without disappearances and dummy hypotheses
            #! This is the part where disappearances and dummy hypotheses are discarded
            #! (this discards the -1 in the first part which are the disappearances, and
            #! the -1 in the second part which are the dummy matchings)
            trackability_scores = trackability_scores_full[reference_matching != -1]
            # ... with penalization
            trackability_scores_penalized = trackability_scores_full_penalized[reference_matching != -1]

            # This last definition of the trackability score takes into account the
            # disappearances and appearances, but not the dummy hypotheses
            dummy_mask = np.zeros(len(reference_matching), dtype=bool)
            dummy_mask[N_pred:][reference_matching[N_pred:] == -1] = True
            trackability_scores_app_dis = trackability_scores_full[~dummy_mask]
            # ... with penalization
            trackability_scores_app_dis_penalized = trackability_scores_full_penalized[~dummy_mask]

        # Store all results in a dictionary
        mhle_dict_results = {
            "trackability_scores_full": trackability_scores_full,
            "trackability_scores": trackability_scores,
            "trackability_scores_app_dis": trackability_scores_app_dis,
            "trackability_scores_full_penalized": trackability_scores_full_penalized,
            "trackability_scores_penalized": trackability_scores_penalized,
            "trackability_scores_app_dis_penalized": trackability_scores_app_dis_penalized,
            "reference_matching": reference_matching,
            "mc_matchings": mc_matchings,
            "mc_samples": mc_samples,
        }

        return mhle_dict_results

def cost_matrix_using_distances_and_TMpenalties(
    predicted_states,
    observations_data,
    covariance_matrices,
    n_spatial_dims: int,
    n_observed_features: int,
    search_radii,
    nonspatial_features_weights,
):
    """
    Defines the matching cost matrix either using either only the standard euclidian distance
    formulation, or like TrackMate does, i.e with weigthed penalty terms for 
    non-spatial features.

    For two non-spatial features f1 and f2, the penalty term is defined as:
    3 * W * abs(f1 - f2) / (f1 + f2), where W is the weight of the feature.
    """

    spatial_predictions_data = predicted_states[:, :n_spatial_dims]
    spatial_observations_data = observations_data[:, :n_spatial_dims]

    sparse_dist_matrix = build_sparse_dist_matrix(
        spatial_predictions_data,
        spatial_observations_data,
        search_radii,
    )

    if nonspatial_features_weights is None:
        return sparse_dist_matrix.power(2)
    else:
        nonspatial_predictions_data = predicted_states[
            :, n_spatial_dims:n_observed_features
        ]
        nonspatial_observations_data = observations_data[
            :, n_spatial_dims:n_observed_features
        ]
        penalties_data = compute_penalties_data(
            nonspatial_predictions_data,
            nonspatial_observations_data,
            nonspatial_features_weights,
            sparse_dist_matrix.row,
            sparse_dist_matrix.col,
        )

        sparse_cost_matrix = sparse_dist_matrix.copy()
    
        sparse_cost_matrix.data = (sparse_dist_matrix.data * (1 + penalties_data)) ** 2
        
        return sparse_cost_matrix




def compute_penalties_data(
    nonspatial_predictions_data,
    nonspatial_observations_data,
    nonspatial_features_weights,
    rows_inds,
    cols_inds,
):

    predictions_features = nonspatial_predictions_data[
        rows_inds
    ]  # shape (n_entries, n_nonspatial_features)
    observations_features = nonspatial_observations_data[cols_inds]

    penalties = (
        3
        * np.abs(predictions_features - observations_features)
        / (predictions_features + observations_features)
    )
    penalties *= nonspatial_features_weights
    penalties_data = np.sum(penalties, axis=1)

    return penalties_data

def cost_matrix_using_loglikelihood_distance(
    predicted_states,
    observations_data,
    covariance_matrices,
    search_radii: list,
):
    """
    Defines the matching cost matrix using the linking likelihoods
    computed using the loglikelihood distance.
    """

    sparse_likelihood_matrix = build_sparse_loglikelihood_matrix(
        predicted_states,
        observations_data,
        covariance_matrices,
        search_radii,
    )
    
    return sparse_likelihood_matrix


def trackability_rematching(
    list_predicted_states_mc,
    list_covariance_matrices,
    observations_data,
    cost_matrix_function,
    list_search_radii,
    prev_max_linking_costs,
):
    list_sparse_cost_matrices = compute_models_cost_matrices(
        list_predicted_states=list_predicted_states_mc,
        list_covariance_matrices=list_covariance_matrices,
        observations_data=observations_data,
        list_search_radii=list_search_radii,
        cost_matrix_function=cost_matrix_function,
    )


    sparse_cost_matrix, _ = mix_models_cost_matrices(
        list_sparse_cost_matrices
    )

    # add dummy hypotheses for appearances and disappearances
    full_matching_cost_matrix = build_full_matching_sparse_dist_matrix(
        sparse_cost_matrix,
        prev_max_linking_costs
    )

    (inds_obs_mc, inds_pred_mc, inds_appearances_mc, inds_disappearances_mc), _ = (
        solve_assignment_sparse_from_full_matrix(
            full_matching_cost_matrix.T, # transpose for results ordered like observations
            initial_shape=(
                observations_data.shape[0],
                list_predicted_states_mc[0].shape[0], 
            ),
        )
    )
    matching_result = reorder_matching_result_for_comparison(
        inds_pred_mc, inds_obs_mc, inds_disappearances_mc, inds_appearances_mc
    )

    return matching_result

def sample_multivariate_normal(mean_cov, n_samples):
    return np.random.multivariate_normal(mean_cov[0], mean_cov[1], n_samples)

def reorder_matching_result_for_comparison(
    inds_pred, inds_obs, inds_disappearances, inds_appearances
):
    """
    Encoding used to represent the results of a LAP in a single 1D array.

    First part of the array is made of the observed indices mixed with -1s to represent
    dummy disappearances, in the order of the predicted indices.

    Second part of the array is made of the appearances indices mixed with -1s to represent
    dummy predictions, in the order of the observed indices.
    """

    list_pred_dis = inds_pred.tolist() + inds_disappearances.tolist()
    first_part = inds_obs.tolist() + [-1] * len(inds_disappearances)
    first_part = np.array(first_part, dtype=int)[np.argsort(list_pred_dis)]

    list_obs_app = inds_obs.tolist() + inds_appearances.tolist()
    second_part = [-1] * len(inds_pred) + inds_appearances.tolist()
    second_part = np.array(second_part, dtype=int)[np.argsort(list_obs_app)]

    return np.concatenate((first_part, second_part))


def assign_model_to_new_kfs(list_sparse_cost_matrices, 
                            new_kf_model_ind, kf_is_starting_mask):
    
    kf_starting_indices = np.argwhere(kf_is_starting_mask).flatten()

    if len(kf_starting_indices) > 0:
        for i_model, sparse_cost_matrix in enumerate(list_sparse_cost_matrices):
            if i_model != new_kf_model_ind:
                
                sparse_cost_matrix = sparse_cost_matrix.tocsr()

                indptr = sparse_cost_matrix.indptr

                indices_to_set = np.concatenate(
                    [np.arange(indptr[row], indptr[row + 1]) for row in kf_starting_indices]
                )

                sparse_cost_matrix.data[indices_to_set] = np.inf

                list_sparse_cost_matrices[i_model] = sparse_cost_matrix.tocoo()

    return list_sparse_cost_matrices


def mix_models_cost_matrices(list_sparse_cost_matrices):
    max_cost_matrix, best_models_matrix = sparse_min_of_matrices(
        list_sparse_cost_matrices
    )

    return max_cost_matrix, best_models_matrix
    
    
def sparse_min_of_matrices(list_sparse_cost_matrices):
    """
    See https://stackoverflow.com/questions/19311353/element-wise-maximum-of-two-sparse-matrices
    """
    shape = list_sparse_cost_matrices[0].shape

    sparse_matrices_as_csr = [
        sparse_matrix.copy().tocsr() for sparse_matrix in list_sparse_cost_matrices
    ]
    for sparse_matrix in sparse_matrices_as_csr:
        sparse_matrix.data += 1 # arbitrary offset to avoid 0s

    # the indices of all elements in both arrays
    idx = np.hstack(
        [(sparse_matrix.row, sparse_matrix.col) for sparse_matrix in list_sparse_cost_matrices]
    )

    # find the set of unique non-zero indices
    idx = tuple(unique_rows(idx.T).T)

    # take the element-wise max over only these indices
    data = np.vstack([sparse_matrix[idx].A for sparse_matrix in sparse_matrices_as_csr])
    data = np.where(data == 0, np.inf, data)
    argmins = np.argmin(data, axis=0)
    argmin_matrix = coo_matrix((argmins, idx), shape=shape, dtype=np.uint8)

    # use argmin indices to get the max values
    min_matrix = coo_matrix(
        (data[argmins, np.arange(data.shape[1])], idx),
        shape=shape
    )

    return min_matrix, argmin_matrix

def unique_rows(a):
    void_type = np.dtype((np.void, a.dtype.itemsize * a.shape[1]))
    b = np.ascontiguousarray(a).view(void_type)
    idx = np.unique(b, return_index=True)[1]
    return a[idx]
    
def compute_models_cost_matrices(
    list_predicted_states,
    list_covariance_matrices,
    observations_data,
    list_search_radii,
    cost_matrix_function,
):

    list_sparse_cost_matrices = []

    iterable = zip(
        list_predicted_states, list_covariance_matrices, list_search_radii
    )

    for predicted_states, covariance_matrices, search_radii in iterable:
        sparse_cost_matrix = cost_matrix_function(
            predicted_states,
            observations_data,
            covariance_matrices,
            search_radii=search_radii,
        )

        list_sparse_cost_matrices.append(sparse_cost_matrix)

    return list_sparse_cost_matrices




if __name__ == "__main__":
    ip = np.array([2,0])
    io = np.array([0,2])
    idi = np.array([1])
    ia = np.array([1,3,4,5])

    print(reorder_matching_result_for_comparison(ip, io, idi, ia))