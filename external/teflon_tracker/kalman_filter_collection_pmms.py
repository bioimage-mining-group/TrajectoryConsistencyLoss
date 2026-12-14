import numpy as np


def my_einsum(A,B,C=None):
    if C is None:
        return np.einsum('ij,ljk->lik', A, B)
    else:
        return np.einsum('ij,ljk,km->lim', A, B, C)
    
def my_einsum_general(A,B):
    return np.einsum('lij,ljk->lik', A, B)


class KalmanFilterCollection():
    def __init__(self, 
                 transition_matrix, observation_matrix,
                 transition_covariance, observation_covariance,
                 n_spatial_dims: int,
                 min_global_gating_distance: float,
                 max_global_gating_distance: float,
                 true_kalman_update: bool = False,
                 iterative_gate_estimation: bool = False,
                 gating_covariance: str = 'predicted',
                 search_radii_multiplier: float = 6.0,
                 inject_learnt_innovation_as_Q: bool = False):
        
        ### THESE PARAMETERS ARE CONSTANT THROUGHOUT THE TRACKING
        self.F = transition_matrix
        self.H = observation_matrix
        self.init_Q_global = transition_covariance # stores the global Q (as opposed to individual Q)
        self.Q = np.zeros((0, *transition_covariance.shape))
        self.R = observation_covariance

        self.n_observed_features, self.n_states_features = observation_matrix.shape
        self.n_spatial_dims = n_spatial_dims
        self.true_kalman_update = true_kalman_update
        self.iterative_gate_estimation = iterative_gate_estimation
        self.gating_covariance = gating_covariance
        self.inject_learnt_innovation_as_Q = inject_learnt_innovation_as_Q

        self.min_global_gating_distance = min_global_gating_distance
        self.max_global_gating_distance = max_global_gating_distance

        ### THESE PARAMETERS MAY VARY THROUGHOUT THE TRACKING
        self.id_track_max = -1
        self.unique_ids = np.array([])
        
        self.states = np.zeros((0, self.n_states_features))
        self.predicted_states = np.zeros((0, self.n_states_features))

        # self.old_states_covariances = np.zeros((0, self.n_states_features, self.n_states_features))
        self.states_covariances = np.zeros((0, self.n_states_features, self.n_states_features))
        self.predicted_covariances = np.zeros((0, self.n_states_features, self.n_states_features))
        
        self.K = np.zeros((0, self.n_states_features, self.n_observed_features))

        if self.iterative_gate_estimation:
            self.n_counts = np.array([])
            self.m = np.zeros((0, self.n_states_features))
            self.M = np.zeros((0, self.n_observed_features, self.n_observed_features))

        self.search_radii_multiplier = search_radii_multiplier
            


    def predict(self):

        predicted_states, predicted_covariances = self.predict_func(
            self.F, self.states, self.states_covariances, self.Q
        )

        self.predicted_states = predicted_states
        self.predicted_covariances = predicted_covariances 

        return self.predicted_states, self.predicted_covariances

    def reduce_collection(self, indices_discard):

        indices_keep = np.setdiff1d(range(self.n_states), indices_discard)
        
        self.states = self.states[indices_keep]
        self.predicted_states = self.predicted_states[indices_keep]
        self.states_covariances = self.states_covariances[indices_keep]
        self.predicted_covariances = self.predicted_covariances[indices_keep]
        
        self.K = self.K[indices_keep]

        if self.iterative_gate_estimation:
            self.n_counts = self.n_counts[indices_keep]
            self.m = self.m[indices_keep]
            self.M = self.M[indices_keep]

        self.unique_ids = self.unique_ids[indices_keep]

        self.Q = self.Q[indices_keep]

    def update(self, new_observations_masked, 
               update_mask,
               gate_estimation_update_mask):
        
        """
        Both 'update_mask' and 'gate_estimation_update_mask' have shape (n_states,).
        """
        
        if update_mask.any():
        
            states, states_covariances, v, S, K = self.update_func(
                new_observations_masked, 
                self.H, 
                self.predicted_states[update_mask], 
                self.predicted_covariances[update_mask], 
                self.R
            )
            #! Beware, states is masked, i.e it has length 'n_updates'

            if not self.true_kalman_update:
                #* This mimics what is done in the original UTrack code,
                #* in which the state is reinitialized with the matched 
                #* observation, while the unobserved features are left
                #* unchanged. This was probably done to prevent unrealistic
                #* updates in the few frames after initialization.
                states[:, :self.n_observed_features] = new_observations_masked

            self.states[update_mask] = states
            self.states_covariances[update_mask] = states_covariances
            self.K[update_mask] = K
            
            if self.iterative_gate_estimation:

                # Both 'update_mask' and 'gate_estimation_update_mask' have shape (n_states,).
                # This last mask is computed to put 'K' and 'v' at the right shape for
                # the update_gate_estimation_func
                if gate_estimation_update_mask.any():
                    gate_estimation_update_mask_reduced = gate_estimation_update_mask[update_mask]

                    n_counts, m, M = self.update_gate_estimation_func(
                        K[gate_estimation_update_mask_reduced], 
                        v[gate_estimation_update_mask_reduced], 
                        self.n_counts, self.m, self.M, self.n_observed_features,
                        gate_estimation_update_mask,
                        self.inject_learnt_innovation_as_Q
                    )

                    old_n_counts = self.n_counts.copy()
                    old_m = self.m.copy()
                    old_M = self.M.copy()

                    old_n_counts[gate_estimation_update_mask] = n_counts
                    old_m[gate_estimation_update_mask] = m
                    old_M[gate_estimation_update_mask] = M

                    self.n_counts = old_n_counts
                    self.m = old_m
                    self.M = old_M

        return self.states, self.states_covariances
    
    def reset(self, new_states, new_states_covariances, 
              reset_mask, gate_estimation_reset_mask, prev_n_m_M=None):
        
        """
        'new_states' and 'new_states_covariances' have shape (n_resets, n_states_features),
        but BEWARE, 'reset_mask' and 'gate_estimation_reset_mask' have shape (n_states,).
        """
        
        n_resets = np.sum(reset_mask)

        if n_resets > 0:

            self.states[reset_mask] = new_states

            self.states_covariances[reset_mask] = new_states_covariances

            if self.iterative_gate_estimation and np.any(gate_estimation_reset_mask):

                n_resets_gates = np.sum(gate_estimation_reset_mask)
                new_Q = np.repeat(self.init_Q_global[None, ...], n_resets_gates, axis=0) # initialize with trivial case, possibly overwrite below

                if prev_n_m_M is None:

                    self.n_counts[gate_estimation_reset_mask] = 1
                    
                    new_m = np.zeros((n_resets_gates, self.n_states_features))
                    self.m[gate_estimation_reset_mask] = new_m

                    # see docstring
                    # covariances = new_states_covariances[gate_estimation_reset_mask[reset_mask]]
                    # new_M = my_einsum(self.H, covariances, self.H.T) + self.R[None, ...]
                    
                    n_new_M = np.sum(gate_estimation_reset_mask[reset_mask])
                    
                    new_M = self.initialize_M(n_new_M, self.n_observed_features, self.H, self.init_Q_global, self.R)

                else: # information available from previous pass
                    new_n, new_m, new_M = prev_n_m_M 
                    self.n_counts[gate_estimation_reset_mask] = new_n
                    self.m[gate_estimation_reset_mask] = new_m
                    self.M[gate_estimation_reset_mask] = new_M

                    new_Q = new_M / new_n[:,None,None]

                self.Q[gate_estimation_reset_mask] = new_Q



    def augment_collection(self, insertion_indices_in_augmented_collection, 
                           new_states, new_states_covariances, 
                           prev_n_m_M=None):

        # From the original insertion_indices, which are the indices that the new states
        # will have in the final array, we need to adjust them to account for the fact that
        # the 'np.insert' function takes indices in the original array, not the final one 
        insertion_indices_in_augmented_collection = np.array(
            insertion_indices_in_augmented_collection
        )
        n_insertions = len(insertion_indices_in_augmented_collection)
        shifted_insertion_indices = insertion_indices_in_augmented_collection - np.arange(n_insertions)

        n_new_obs = len(new_states)

        new_ids = np.arange(self.id_track_max + 1, self.id_track_max + 1 + n_new_obs)
        self.id_track_max += n_new_obs
        # self.unique_ids = np.concatenate((self.unique_ids, new_ids))
        self.unique_ids = np.insert(self.unique_ids, shifted_insertion_indices, new_ids)

        # add new states
        # self.states = np.concatenate((self.states, new_states))
        self.states = np.insert(self.states, shifted_insertion_indices, new_states, axis=0)
        # add new states covariances
        # self.states_covariances = np.concatenate(
        #     (self.states_covariances, new_states_covariances)
        # )
        self.states_covariances = np.insert(self.states_covariances, shifted_insertion_indices, 
                                            new_states_covariances, axis=0)

        # self.K = np.concatenate(
        #     (self.K, np.zeros((n_new_obs, self.n_states_features, self.n_observed_features)))
        # )
        new_Ks = np.zeros((n_new_obs, self.n_states_features, self.n_observed_features))
        self.K = np.insert(self.K, shifted_insertion_indices, new_Ks, axis=0)

        new_Q = np.repeat(self.init_Q_global[None, ...], n_new_obs, axis=0) # initialize with trivial case, possibly overwrite below

        if self.iterative_gate_estimation:
            if prev_n_m_M is None:
                new_n = np.ones(n_new_obs)
                new_m = np.zeros((n_new_obs, self.n_states_features))
                
                # new_M = my_einsum(self.H, new_states_covariances, self.H.T) + self.R[None, ...]
            
                new_M = self.initialize_M(n_new_obs, self.n_observed_features, self.H, self.init_Q_global, self.R)


            else:
                new_n, new_m, new_M = prev_n_m_M

                if self.inject_learnt_innovation_as_Q:
                    new_Q = new_M / new_n[:,None,None]
            # self.n_counts = np.concatenate((self.n_counts, new_n))
            # self.m = np.concatenate((self.m, new_m))
            # self.M = np.concatenate((self.M, new_M))
            self.n_counts = np.insert(self.n_counts, shifted_insertion_indices, new_n)
            self.m = np.insert(self.m, shifted_insertion_indices, new_m, axis=0)
            self.M = np.insert(self.M, shifted_insertion_indices, new_M, axis=0)

        self.Q = np.insert(self.Q, shifted_insertion_indices, new_Q, axis=0)

    def permute(self, permutation_indices):
        self.unique_ids = self.unique_ids[permutation_indices]
        self.states = self.states[permutation_indices]
        self.predicted_states = self.predicted_states[permutation_indices]
        self.states_covariances = self.states_covariances[permutation_indices]
        self.predicted_covariances = self.predicted_covariances[permutation_indices]
        self.K = self.K[permutation_indices]
        self.Q = self.Q[permutation_indices]

        if self.iterative_gate_estimation:
            self.n_counts = self.n_counts[permutation_indices]
            self.m = self.m[permutation_indices]
            self.M = self.M[permutation_indices]


    @property
    def n_states(self):
        return len(self.states)
    
    @property
    def search_radii(self):
        if self.iterative_gate_estimation:
            if self.gating_covariance == 'predicted':
                covariances = self.predicted_covariances
            elif self.gating_covariance == 'learnt_innovation':
                covariances = self.M / self.n_counts[:,None,None]
            else:
                raise NotImplementedError

            radii = self.search_radii_func(covariances, self.n_spatial_dims, self.search_radii_multiplier)

            radii = np.clip(radii, self.min_global_gating_distance, self.max_global_gating_distance)
        else:
            radii = np.ones(self.n_states) * self.max_global_gating_distance
        return radii
        
    def predict_func(self, F, states, states_covariances, Q):
        predicted_states = np.einsum('ij,lj->li',F, states)
        # Increase uncertainty
        predicted_covariances = my_einsum(F, states_covariances, F.T) + Q
        
        return predicted_states, predicted_covariances


    def update_func(self, new_observations_masked, H, 
                    predicted_states_masked, predicted_covariances_masked,
                    R):
        """
        v has shape (dim_obs)
        S has shape (dim_obs, dim_obs)
        K has shape (dim_state, dim_obs)
        """

        # Innovation (additional information brought by new measurement)
        v = new_observations_masked - np.einsum('ij,lj->li', H, predicted_states_masked)       
        # Innovation covariance
        S = my_einsum(H, predicted_covariances_masked, H.T) + R[None, ...]
        
        # Kalman gain (how much we should trust the new info)
        # K = cov H.T S-1 
        K = my_einsum_general(
            predicted_covariances_masked, 
            my_einsum(H.T, np.linalg.pinv(S, hermitian=True))
        )

        states = predicted_states_masked + np.einsum('lij,lj->li', K, v)
        # Decrease uncertainty
        states_covariances = predicted_covariances_masked - np.einsum('lij,ljk,lmk->lim', K, S, K) # the transpose is done in the indices

        return states, states_covariances, v, S, K


    def update_gate_estimation_func(self, K, v, n_counts, m, M, n_observed_features,
                                    gate_estimation_update_mask,
                                    inject_learnt_innovation_as_Q):
        """
        See "Piecewise-Stationary Motion Modeling and Iterative Smoothing 
        to Track Heterogeneous Particle Motions in Dense Environments", 
        equation (3.19)

        K has shape (dim_state, dim_obs)
        v has shape (dim_obs)
        delta has shape (dim_state)
        m has shape (dim_state)
        M (dim_obs, dim_obs)
        """

        m_masked = m[gate_estimation_update_mask]
        M_masked = M[gate_estimation_update_mask]
        n_counts_masked = n_counts[gate_estimation_update_mask]

        # K@v
        delta = np.einsum('lij,lj->li', K, v)
        new_n_counts = n_counts_masked + 1
        
        new_m = m_masked + (delta - m_masked) / n_counts_masked[: , None]
        diff = delta - new_m # store value for efficiency
        
        #! For now, use only the projection on the observed features
        #! (this is equivalent to the projection HSH.T)
        new_M = M_masked + np.einsum('li,lj->lij',diff,diff)[..., :n_observed_features, :n_observed_features]

        if inject_learnt_innovation_as_Q:
            self.Q = new_M / new_n_counts[:,None,None]

        return new_n_counts, new_m, new_M


    def search_radii_func(self, covariances, n_spatial_dims, search_radii_multiplier):
        average_variances = np.einsum(
            'lii->l', 
            covariances[:,:n_spatial_dims, :n_spatial_dims]
        ) / n_spatial_dims
                
        return search_radii_multiplier * np.sqrt(average_variances)


    def initialize_M(self, n_new, n_observed_features, H, Q, R):

        new_M = np.zeros((n_new, n_observed_features, n_observed_features))

        new_M[...,:,:] = H @ Q @ H.T + R
        
        return new_M