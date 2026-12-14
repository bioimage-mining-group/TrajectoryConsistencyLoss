import json
from os import mkdir
import numpy as np
from tqdm import tqdm
from time import time

from teflon_tracker.kalman_filter_numba import KalmanFilter
from typing import Union
from functools import partial
from tqdm.contrib.concurrent import process_map
import os

from lab_utils.assignment.linear_assignment_solvers import \
    (solve_assignment_dense_from_coords, solve_assignment_sparse_from_coords, build_sparse_dist_matrix,
    build_full_matching_sparse_dist_matrix, solve_assignment_sparse_from_full_matrix)


"""
TODO:
- forward backward 
    - when implemented, add possibility to use a true kalman update on the last pass
- learn transition covariance
- make code parallel, especially for trackability
"""


class Tracker:

    def __init__(self, n_spatial_dims: int, n_observed_features: int, dynamics_models: Union[str, list],
                 global_gating_distance: float = None, iterative_gate_estimation: bool = False,
                 gating_covariance: str = 'predicted',
                 estimate_trackability: bool = False, n_samplings_trackability: int = 20,
                 save_folder_path: str = None, true_kalman_update: bool = False,
                 sparse_assignment: bool = False, multiprocessing: bool = False,
                 progress_bars: bool = True):
        """
        Parameters
        ----------
        n_spatial_dims : int
            number of spatial dimensions
        n_observed_features : int
            number of observed features (n_spatial_dims usually have to be part of the observed features)
        dynamics_models : str or list of size n_spatial_dims + n_features
            'brownian' or 'directed' for each entry
        global_gating_distance : float
            maximum gating distance, defaults to None
        iterative_gate_estimation : bool
            whether to use iterative gate estimation or not
        gating_covariance : str
            which gating covariance to use when 'iterative_gate_estimation' is set to True.
            'predicted' or 'learnt_innovation', defaults to 'predicted'
        estimate_trackability : bool
            whether to estimate trackability scores or not
        n_samplings_trackability : int
            number of samplings to estimate trackability scores
        save_folder_path : str
            path to folder where to save tracking summary at each frame.
            Defaults to None, in which case no data is saved.
        true_kalman_update : bool
            when set to False (the default), after a track and an observation are matched,
            the state is forced to reinitialize onto the matched observation
        sparse_assignment : bool
            whether to use a sparse assignment algorithm or not
        multiprocessing : bool
            whether to use multiprocessing or not to compute trackability scores
        progress_bars : bool
            whether to display progress bars or not
        """

        self.n_spatial_dims = n_spatial_dims
        self.n_observed_features = n_observed_features
        self.dynamics_models = dynamics_models

        self.global_gating_distance = global_gating_distance
        self.iterative_gate_estimation = iterative_gate_estimation
        self.gating_covariance = gating_covariance
        self.estimate_trackability = estimate_trackability
        self.n_samplings_trackability = n_samplings_trackability

        if type(dynamics_models) == str:
            self.dynamics_models = [dynamics_models] * n_observed_features

        self.n_states_features = sum(
            [2 if model == 'directed' else 1 if model == 'brownian' else 0 for model in self.dynamics_models]
        )

        self.base_transition_matrix = self.__build_base_transition_matrix(
            self.dynamics_models, self.n_states_features, self.n_observed_features
        )
        self.base_observation_matrix = self.__build_base_observation_matrix(
            self.n_states_features, self.n_observed_features
        )

        self.save_folder_path = save_folder_path
        self.save_data = not(save_folder_path is None)

        self.true_kalman_update = true_kalman_update

        self.sparse_assignment = sparse_assignment
        self.multiprocessing = multiprocessing
        self.progress_bars = progress_bars

    
    def __build_base_transition_matrix(self, dynamics_models, n_states_features, n_observed_features):


        # identity matrix for brownian and directed motion
        base_transition_matrix = np.eye(n_states_features)

        # add special entries for directed motion
        inds_directed = [i for i, model in enumerate(dynamics_models) if model == 'directed']

        for i, ind_directed in enumerate(inds_directed):
            base_transition_matrix[ind_directed, n_observed_features + i] = 1

        return base_transition_matrix
    

    def __build_base_observation_matrix(self, n_states_features, n_observed_features):

        base_observation_matrix = np.zeros((n_observed_features, n_states_features))
        base_observation_matrix[(range(n_observed_features), range(n_observed_features))] = 1

        return base_observation_matrix

    
    def __update_transition_matrix(self, transition_matrix, dt, n_observed_features, dynamics_models):

        if dt is None:
            return None

        # add special entries for directed motion
        inds_directed = [i for i, model in enumerate(dynamics_models) if model == 'directed']

        for i, ind_directed in enumerate(inds_directed):
            transition_matrix[ind_directed, n_observed_features + i] = dt

        return transition_matrix




    def __build_transition_covariance_matrix(self, dt, transition_std_vector, dynamics_models,
                                             n_states_features, n_observed_features):
        """
        This makes the assumption that the transition noise is given on the "spatial" features
        (i.e. the first n_observed_features features), and that the noise on the possible
        velocity features is proportional to the noise on the spatial features.
        """
        
        if dt is None:
            return None

        transition_covariance_matrix = np.zeros((n_states_features, n_states_features))

        counter_directed = 0

        for ind_feature, (model, transition_std) in enumerate(zip(dynamics_models, transition_std_vector)):

            if model == 'brownian':
                transition_covariance_matrix[ind_feature, ind_feature] = dt  * transition_std**2

            elif model == 'directed':

                shifted_index = n_observed_features + counter_directed

                transition_covariance_matrix[ind_feature, ind_feature] = (dt**3)/3 * transition_std**2
                transition_covariance_matrix[ind_feature, shifted_index] = dt**2/2 * transition_std**2
                transition_covariance_matrix[shifted_index, ind_feature] = dt**2/2 * transition_std**2
                transition_covariance_matrix[shifted_index, shifted_index] = dt  * transition_std**2

                counter_directed += 1

        return transition_covariance_matrix



    def track(self, observations, observation_std_vector, transition_std_vector,
              states_initial_covariance, list_dts=None, output_in_napari_format: bool = False,
              output_metrics_dict: bool = False):

        """
        Parameters
        ----------
        observations : list of numpy arrays 
            list of observations, each of shape (n_observations_at_t, n_observed_features)
        observation_std_vector : list of floats, shape (n_observed_features)
            list of observation noise std values, one for each observed feature
        transition_std_vector : list of floats, shape (n_observed_features)
            list of transition noise std values, one for each observed feature
        states_initial_covariance : numpy array of shape (n_states_features, n_states_features)
            initial covariance matrix for the states
        list_dts : list of floats
            list of time intervals between each observation
        output_in_napari_format : bool
            whether to output the tracks in napari-compatible format or not
        output_metrics_dict : bool
            whether to output the metrics dictionary or not
        """

        tracks = []
        kalman_filters = []
        index_track = 0

        if list_dts is None:
            list_dts = [1] * (len(observations) - 1)
        list_dts = [None] + list_dts # account for initialization

        mhle_dict_results = None
        trackability_scores = None
        trackability_scores_full = None

        observation_matrix = self.base_observation_matrix.copy()
        observation_covariance_matrix = np.diag(observation_std_vector)**2

        trackability_scores_full = []
        trackability_scores = []

        dict_trackability = {}

        iterable = tqdm(list_dts, leave=False) if self.progress_bars else list_dts

        global_t_before = 0
        global_t_extract = 0
        global_t_link = 0
        global_t_update = 0
        global_t_full = 0
        global_t_dis = 0
        global_t_app = 0
        global_t_total = 0

        for frame_index, dt in enumerate(iterable):

            self.frame_index = frame_index
            
            #* TRACKING BETWEEN frame_index-1 AND frame_index
            t00 = time()
            t0 = time()

            transition_matrix = self.__update_transition_matrix(
                self.base_transition_matrix, dt, self.n_observed_features, self.dynamics_models
            )
            transition_covariance_matrix = self.__build_transition_covariance_matrix(
                dt, transition_std_vector, self.dynamics_models,
                self.n_states_features, self.n_observed_features
            )

            ### UPDATING KALMAN FILTERS WITH NEW dt
            for kalman_filter in kalman_filters:
                # Change the transition matrix
                kalman_filter.F = transition_matrix.copy()
                # Change the transition covariance matrix
                kalman_filter.Q = transition_covariance_matrix.copy()
            ###
            t_before = time() - t0
            global_t_before += t_before

            t0 = time()
            ### INITIALIZATION IF T=0 ELSE PREDICTION
            predictions_at_t = [tuple(kf.predict()) for kf in kalman_filters] if frame_index > 0 else []
            observations_at_t = np.array(observations[frame_index])
            t_extract = time() - t0
            global_t_extract += t_extract

            t0 = time()
            if len(predictions_at_t) == 0 or len(observations_at_t) == 0:
                # no current states or no observations
                predictions_at_t = []
                observations_spatial_means = []
                search_radii = []

                inds_pred = np.array([])
                inds_obs = np.array([])
                inds_disappearances = np.arange(len(predictions_at_t))
                inds_appearances = np.arange(len(observations_at_t))

            else:
                if self.iterative_gate_estimation:
                    search_radii = [kf.search_radius for kf in kalman_filters]
                else:
                    search_radii = None

                # use only spatial features for now while Bhatthacharyya distance is not implemented
                predictions_spatial_means = [mean[:self.n_spatial_dims] for mean, _ in predictions_at_t]
                observations_spatial_means = observations_at_t[:,:self.n_spatial_dims]

                inds_pred, inds_obs, inds_disappearances, inds_appearances = \
                    link_predictions_and_observations_using_positions(
                        predictions_data=predictions_spatial_means, 
                        observations_data=observations_spatial_means, 
                        global_gating_distance=self.global_gating_distance, 
                        search_radii=search_radii
                    )
            t_link = time() - t0
            global_t_link += t_link

            ######### trackability ##############
            if self.estimate_trackability:

                mhle_dict_results = self.__estimate_trackability_scores(
                    predictions_at_t=predictions_at_t, 
                    observations_spatial_means=observations_spatial_means,
                    inds_pred=inds_pred, 
                    inds_obs=inds_obs, 
                    inds_disappearances=inds_disappearances, 
                    inds_appearances=inds_appearances, 
                    global_gating_distance=self.global_gating_distance, 
                    search_radii=search_radii, 
                    n_samplings_trackability=self.n_samplings_trackability, 
                    n_spatial_dims=self.n_spatial_dims
                )
                trackability_scores.append(np.mean(mhle_dict_results['trackability_scores']))
                trackability_scores_full.append(mhle_dict_results['trackability_scores_full'])

                # 
                kf_ids_linked_and_disapp = [kf.index for kf in kalman_filters]
                ty_scores_linked_and_disapp = mhle_dict_results['trackability_scores_app_dis'][:len(kf_ids_linked_and_disapp)]
                for kf_id, ty_score in zip(kf_ids_linked_and_disapp, ty_scores_linked_and_disapp):
                    if kf_id in dict_trackability:
                        dict_trackability[kf_id].append(ty_score)
                    else:
                        dict_trackability[kf_id] = [ty_score]
            ######### end trackability ##########

            t0 = time()
            t_update = 0
            ### "FAKE" UPDATE
            for i, (ind_pred, ind_obs) in enumerate(zip(inds_pred, inds_obs)):
                kalman_filter = kalman_filters[ind_pred]
                matched_observation = observations_at_t[ind_obs]

                t1 = time()
                state, _ = kalman_filter.update(matched_observation)
                t_update += time() - t1
                if not self.true_kalman_update:
                    #* This mimics what is done in the original UTrack code,
                    #* in which the state is reinitialized with the matched 
                    #* observation, while the unobserved features are left
                    #* unchanged. This was probably done to prevent unrealistic
                    #* updates in the few frames after initialization.
                    kalman_filter.state = np.array([
                        *matched_observation, *state[self.n_observed_features:]
                    ])

                # if self.estimate_trackability:
                #     kalman_filter.trackability = mhle_dict_results['trackability_scores'][i] #! NO !!!


                kalman_filters[ind_pred] = kalman_filter
                tracks[kalman_filter.index].append([frame_index, *matched_observation])
            ###
            t_full = time() - t0
            global_t_update += t_update
            global_t_full += t_full

            t0 = time()
            ### MANAGING DISAPPEARANCES
            # kalman_filters_copy = []
            # kalman_filters_discarded = []
            # set_disappearances = set(inds_disappearances)
            # for ind_state, state in enumerate(kalman_filters):
            #     if not ind_state in set_disappearances:
            #         kalman_filters_copy.append(state)
            #     else:
            #         kalman_filters_discarded.append(state)
            
            # kalman_filters = kalman_filters_copy
            kalman_filters_discarded = [kalman_filters[ind] for ind in inds_disappearances]
            kalman_filters = [kalman_filters[ind] for ind in inds_pred]
            ###
            t_dis = time() - t0
            global_t_dis += t_dis

            t0 = time()
            ### MANAGING APPEARANCES
            if self.estimate_trackability:
                # add trackability scores due to appearances 
                # this is done before initializing the new Kalman filters
                # to use the current value of index_track to navigate the
                # trackability scores array
                kf_ids_app = range(index_track, index_track+len(inds_appearances))
                ty_scores_app = mhle_dict_results['trackability_scores_app_dis'][len(kf_ids_linked_and_disapp):]
                for kf_id, ty_score in zip(kf_ids_app, ty_scores_app):
                    if kf_id in dict_trackability:
                        dict_trackability[kf_id].append(ty_score)
                    else:
                        dict_trackability[kf_id] = [ty_score]
            
            for i, ind_to_appear in enumerate(inds_appearances):

                new_observation = observations_at_t[ind_to_appear]

                new_kalman_filter = KalmanFilter(
                    transition_matrix=transition_matrix,
                    observation_matrix=observation_matrix,
                    transition_covariance=transition_covariance_matrix,
                    observation_covariance=observation_covariance_matrix,
                    index=index_track,
                    n_spatial_dims=self.n_spatial_dims,
                    iterative_gate_estimation=self.iterative_gate_estimation,
                    gating_covariance=self.gating_covariance,
                )

                new_kalman_filter.initialize_state(
                    state=np.array([*new_observation, *np.zeros(self.n_states_features - self.n_observed_features)]),
                    state_covariance=states_initial_covariance
                )

                kalman_filters.append(new_kalman_filter)

                tracks.append([[frame_index, *new_observation]])

                index_track += 1
            ###
            t_app = time() - t0
            t_total = time() - t00
            global_t_app += t_app
            global_t_total += t_total


            if self.save_data:
                self.__save_data(frame_index, dt, kalman_filters, kalman_filters_discarded, observations_at_t,
                                 inds_pred, inds_obs, inds_disappearances, inds_appearances, mhle_dict_results,
                                 self.save_folder_path)
                
            # END OF FRAME LOOP
                
        if self.save_data:
            self.__write_tracks_csv(
                self.__convert_to_napari_format(tracks),
                self.save_folder_path
            )

        print(f'time before linking: {global_t_before:.3f} s, {100*global_t_before/global_t_total:.3f}%')
        print(f'time extracting pred and obs: {global_t_extract:.3f} s, {100*global_t_extract/global_t_total:.3f}%')
        print(f'time linking: {global_t_link:.3f} s, {100*global_t_link/global_t_total:.3f}%')
        print(f'Update time: {global_t_full:.3f} s, {100*global_t_update/global_t_full:.3f}% of kf update, {100*global_t_full/global_t_total:.3f}%')
        print(f'Disappearances time: {global_t_dis:.3f} s, {100*global_t_dis/global_t_total:.3f}%')
        print(f'Appearances time: {global_t_app:.3f} s, {100*global_t_app/global_t_total:.3f}%')
        tracks_napari = self.__convert_to_napari_format(tracks)
        dict_lifetimes = {
            index: count for index,count in \
                zip(*np.unique(tracks_napari[:,0], return_counts=True))
        }
                

        if output_in_napari_format:
            tracks = tracks_napari

        if output_metrics_dict:

            # dict_lifetimes = {
            #     index: len(tys) for index, tys in dict_trackability.items()
            # }

            return tracks, {
                'trackability_scores': trackability_scores,
                'trackability_scores_full': trackability_scores_full,
                'dict_trackability': dict_trackability,
                'dict_lifetimes': dict_lifetimes,
            }

        if self.estimate_trackability:
            return tracks, trackability_scores
        else:
            return tracks
    

    def __save_data(self, frame_index, dt, kalman_filters, kalman_filters_discarded, observations,
                    inds_pred, inds_obs, inds_disappearances, inds_appearances, mhle_dict_results,
                    save_folder_path):

        if self.iterative_gate_estimation:
            effective_search_radii = [kf.search_radius for kf in kalman_filters]
            effective_search_radii_discarded = [kf.search_radius for kf in kalman_filters_discarded]
        elif not(self.iterative_gate_estimation) and not(self.global_gating_distance is None):
            effective_search_radii = [self.global_gating_distance] * len(kalman_filters)
            effective_search_radii_discarded = [self.global_gating_distance] * len(kalman_filters_discarded)
        else:
            effective_search_radii = [None] * len(kalman_filters)
            effective_search_radii_discarded = [None] * len(kalman_filters_discarded)

        kfs_as_dict = {
            kf.index: {
                'old_state': self.__convert_to_list(kf.old_state),
                'old_state_covariance': self.__convert_to_list(kf.old_state_covariance),
                'predicted_state': self.__convert_to_list(kf.predicted_state),
                'predicted_covariance': self.__convert_to_list(kf.predicted_covariance),
                'state': self.__convert_to_list(kf.state),
                'state_covariance': self.__convert_to_list(kf.state_covariance),
                'search_radius': search_radius,
                'edge_trackability': kf.trackability if self.estimate_trackability else None
            }
            for kf, search_radius in zip(kalman_filters, effective_search_radii)
        }

        kfs_discarded_as_dict = {
            kf.index: {
                'old_state': self.__convert_to_list(kf.old_state),
                'old_state_covariance': self.__convert_to_list(kf.old_state_covariance),
                'predicted_state': self.__convert_to_list(kf.predicted_state),
                'predicted_covariance': self.__convert_to_list(kf.predicted_covariance),
                'state': self.__convert_to_list(kf.state),
                'state_covariance': self.__convert_to_list(kf.state_covariance),
                'search_radius': search_radius,
            }
            for kf, search_radius in zip(kalman_filters_discarded, effective_search_radii_discarded)
        }

        matching_as_dict = {
            'inds_pred': self.__convert_to_list(inds_pred),
            'inds_obs': self.__convert_to_list(inds_obs),
            'inds_disappearances': self.__convert_to_list(inds_disappearances),
            'inds_appearances': self.__convert_to_list(inds_appearances)
        }

        if not(mhle_dict_results is None):
            mhle_results_as_dict = {
                key: self.__convert_to_list(value) for key, value in mhle_dict_results.items()
            }


        json_dict = {
            'description': f'Linking from frame {frame_index-1} to frame {frame_index}',
            'frame_index': frame_index,
            'dt': dt,
            'kalman_filters': kfs_as_dict,
            'kalman_filters_discarded': kfs_discarded_as_dict,
            'observations': self.__convert_to_list(observations),
            'matching': matching_as_dict,
            'mhle_results': mhle_results_as_dict if not(mhle_dict_results is None) else None
        }

        
        file_name = f'frame_{str(frame_index-1).zfill(5)}_to_{str(frame_index).zfill(5)}.json'
        save_folder_path_this_frame = f'{save_folder_path}/{file_name}'

        with open(f'{save_folder_path_this_frame}', 'w') as json_file:
            # json_file.write(json.dumps(json_dict))
            json.dump(json_dict, json_file, indent=4)

    def __convert_to_list(self, element):

        if hasattr(element, 'tolist'):
            return element.tolist()
        elif isinstance(element, range):
            return list(element)
        else:
            return element
        
    def __convert_to_napari_format(self, tracks):

        napari_tracks = []

        for ind_track, track in enumerate(tracks, start=0):
            for t in track:
                napari_tracks.append([ind_track, *t[:self.n_spatial_dims+1]])

        return np.array(napari_tracks)
    
    def __estimate_trackability_scores(self, predictions_at_t, observations_spatial_means,
                                       inds_pred, inds_obs, inds_disappearances, inds_appearances, 
                                       global_gating_distance, 
                                       search_radii, n_samplings_trackability, n_spatial_dims):
        """
        #! THIS VERSION (WHICH MATCHES THE ORIGINAL UTRACK VERSION) CONSIDERS
        #! ASSIGNMENTS WITH SAME/DIFFERENT INDICES, AND APPEARANCES BUT NOT DISAPPEARANCES 
        """

        reference_matching = reorder_matching_result_for_comparison(
            inds_pred, inds_obs, inds_disappearances, inds_appearances
        ).reshape(1,-1)
        
        if len(inds_pred) != 0: # if one of the side of the bipartite graph is not empty
            if self.multiprocessing:

                func_parallel = partial(trackability_rematching,
                    predictions_at_t=predictions_at_t, 
                    observations_spatial_means=observations_spatial_means, 
                    global_gating_distance=global_gating_distance, 
                    search_radii=search_radii, 
                    n_spatial_dims=n_spatial_dims,
                    reseed=True
                )

                if self.progress_bars:
                    sampling_results = process_map(
                        func_parallel, 
                        range(n_samplings_trackability), 
                        max_workers=os.cpu_count()-1,
                        leave=False
                    )
                else:
                    raise NotImplementedError
            else: 

                sampling_results = []
                iterable = tqdm(range(n_samplings_trackability), leave=False) \
                    if self.progress_bars else range(n_samplings_trackability)

                for _ in iterable:
                    result = trackability_rematching(
                        None,predictions_at_t, observations_spatial_means, global_gating_distance, 
                        search_radii, n_spatial_dims
                    )
    
                    sampling_results.append(result)
                
            mc_matchings = np.array([elem[0] for elem in sampling_results])
            mc_samples = np.array([elem[1] for elem in sampling_results])

            assignment_comparisons = np.equal(reference_matching, mc_matchings)

            trackability_scores_full = np.mean(assignment_comparisons, axis=0)
            #! This is the part where disappearances and dummy hypotheses are discarded
            #! (this discards the -1 in the first part which are the disappearances, and
            #! the -1 in the second part which are the dummy matchings)
            assignment_comparisons = assignment_comparisons[:,reference_matching.flatten() != -1]
            trackability_scores = np.mean(assignment_comparisons, axis=0)

            N_pred = len(inds_pred) + len(inds_disappearances)
            first_part = trackability_scores_full[:N_pred]
            second_part = trackability_scores_full[N_pred:][reference_matching.flatten()[N_pred:] != -1]
            trackabilty_scores_app_dis = np.concatenate((first_part, second_part))
        else:
            trackability_scores_full = np.ones(
                len(inds_disappearances)+len(inds_appearances)
            )
            trackability_scores = np.ones(len(inds_appearances))
            trackabilty_scores_app_dis = np.ones(
                len(inds_disappearances)+len(inds_appearances)
            )
            mc_matchings = None
            mc_samples = None
        

        mhle_dict_results = {
            'trackability_scores_full': trackability_scores_full,
            'trackability_scores': trackability_scores,
            'trackability_scores_app_dis': trackabilty_scores_app_dis,
            'reference_matching': reference_matching,
            'mc_matchings': mc_matchings,
            'mc_samples': mc_samples
        }

        return mhle_dict_results
    
    def __write_tracks_csv(self, tracks, save_folder_path):

        np.savetxt(f'{save_folder_path}/tracks.csv', tracks, delimiter=',')




def trackability_rematching(foo, predictions_at_t, observations_spatial_means, global_gating_distance,
                            search_radii, n_spatial_dims, reseed: bool =False):
    
    #* Initialize random number generator to prevent multiprocessing 
    #* from using the same seed for all processes
    rng = np.random.default_rng() if reseed else np.random

    #OPTIM : only sample the spatial part of the predictions + can it all be done in one go 
    # instead of looping over the predictions ?
    predictions_spatial_sample = [rng.multivariate_normal(mean, cov)[:n_spatial_dims] for mean, cov in predictions_at_t]

    #? Should we perform gating again when calculating trackability ?
    inds_pred_mc, inds_obs_mc, inds_disappearances_mc, inds_appearances_mc = \
        link_predictions_and_observations_using_positions(
            predictions_spatial_sample, observations_spatial_means, 
            global_gating_distance, search_radii
        )
    
    matching_result = reorder_matching_result_for_comparison(
        inds_pred_mc, inds_obs_mc, inds_disappearances_mc, inds_appearances_mc
    )

    return matching_result, predictions_spatial_sample

def link_predictions_and_observations_using_positions(
        predictions_data, observations_data, global_gating_distance: float = None, 
        search_radii: list = None
    ):

    if global_gating_distance is None and not(search_radii is None):
        global_gating_distance = np.max(search_radii)
    
    sparse_dist_matrix = build_sparse_dist_matrix(
        predictions_data, observations_data,
        global_gating_distance, search_radii
    )

    full_matching_distance_matrix = build_full_matching_sparse_dist_matrix(
        sparse_dist_matrix.power(2) # minimize squared distances
    )

    ### IF NEED BE, MODIFY THE DISTANCE MATRIX TO YOUR LIKING
    # write modifications here
    ###

    (inds_pred, inds_obs, inds_disappearances, inds_appearances), _ = solve_assignment_sparse_from_full_matrix(
        full_matching_distance_matrix,
        initial_shape=(len(predictions_data), len(observations_data))
    )

    return inds_pred, inds_obs, inds_disappearances, inds_appearances

def reorder_matching_result_for_comparison(inds_pred, inds_obs, inds_disappearances, inds_appearances):
    """
    First part is made of the observed indices mixed with -1s to represent
    dummy disappearances, in the order of the predicted indices.

    Second part is made of the appearances indices mixed with -1s to represent
    dummy predictions, in the order of the observed indices.
    """

    list_pred_dis = inds_pred.tolist() + inds_disappearances.tolist()
    first_part = inds_obs.tolist() + [-1] * len(inds_disappearances)
    first_part = np.array(first_part, dtype=int)[np.argsort(list_pred_dis)]

    list_obs_app = inds_obs.tolist() + inds_appearances.tolist()
    second_part = [-1] * len(inds_pred) + inds_appearances.tolist()
    second_part = np.array(second_part, dtype=int)[np.argsort(list_obs_app)]

    return np.concatenate((first_part, second_part))




       

            
    