import numpy as np
import numba

class KalmanFilterCollection():
    def __init__(self, 
                 transition_matrix, observation_matrix,
                 transition_covariance, observation_covariance,
                 n_spatial_dims: int,
                 true_kalman_update: bool = False,
                 iterative_gate_estimation: bool = False,
                 gating_covariance: str = 'predicted'):
        
        ### THESE PARAMETERS ARE CONSTANT THROUGHOUT THE TRACKING
        self.F = transition_matrix
        self.H = observation_matrix
        self.Q = transition_covariance
        self.R = observation_covariance

        self.n_observed_features, self.n_states_features = observation_matrix.shape
        self.n_spatial_dims = n_spatial_dims
        self.true_kalman_update = true_kalman_update
        self.iterative_gate_estimation = iterative_gate_estimation
        self.gating_covariance = gating_covariance

        ### THESE PARAMETERS MAY VARY THROUGHOUT THE TRACKING
        self.id_track_max = -1
        self.unique_ids = np.array([])
        
        self.states = np.zeros((0, self.n_states_features))
        self.predicted_states = np.zeros((0, self.n_states_features))

        # self.old_states_covariances = np.zeros((0, self.n_states_features, self.n_states_features))
        self.states_covariances = np.zeros((0, self.n_states_features, self.n_states_features))
        self.predicted_covariances = np.zeros((0, self.n_states_features, self.n_states_features))
        
        if self.iterative_gate_estimation:
            self.n_counts = np.array([])
            self.m = np.zeros((0, self.n_states_features))
            self.M = np.zeros((0, self.n_observed_features, self.n_observed_features))
            


    def predict(self):

        predicted_states, predicted_covariances = predict_func(
            self.F, self.states, self.states_covariances, self.Q
        )

        self.predicted_states = predicted_states
        self.predicted_covariances = predicted_covariances 

        return self.predicted_states, self.predicted_covariances

    def reduce_collection(self, indices_discard):

        indices_keep = np.setdiff1d(range(self.n_states), indices_discard)

        # old_states_discard = self.old_states[indices_discard]
        # states_discard = self.states[indices_discard]
        # old_states_covariances_discard = self.old_states_covariances[indices_discard]
        # states_covariances_discard = self.states_covariances[indices_discard]
        # n_counts_discard = self.n_counts[indices_discard]
        # m_discard = self.m[indices_discard]
        # M_discard = self.M[indices_discard]
        
        self.states = self.states[indices_keep]
        self.predicted_states = self.predicted_states[indices_keep]
        self.states_covariances = self.states_covariances[indices_keep]
        self.predicted_covariances = self.predicted_covariances[indices_keep]
        self.n_counts = self.n_counts[indices_keep]
        self.m = self.m[indices_keep]
        self.M = self.M[indices_keep]

        self.unique_ids = self.unique_ids[indices_keep]

    def update(self, new_observations):
        
        states, states_covariances, v, S, K = update_func(
            new_observations, self.H, self.predicted_states, 
            self.predicted_covariances, self.R,
        )

        if not self.true_kalman_update:
            #* This mimics what is done in the original UTrack code,
            #* in which the state is reinitialized with the matched 
            #* observation, while the unobserved features are left
            #* unchanged. This was probably done to prevent unrealistic
            #* updates in the few frames after initialization.
            states[:, :self.n_observed_features] = new_observations

        self.states = states
        self.states_covariances = states_covariances
        self.v = v
        self.S = S
        self.K = K
        
        if self.iterative_gate_estimation:
            n_counts, m, M = update_gate_estimation_func(
                K, v, self.n_counts, self.m, self.M, self.n_observed_features
            )

            self.n_counts = n_counts
            self.m = m
            self.M = M

        return self.states, self.states_covariances

    def augment_collection(self, new_observations, new_states_covariances):

        n_new_obs = len(new_observations)

        new_ids = np.arange(self.id_track_max + 1, self.id_track_max + 1 + n_new_obs)
        self.id_track_max += n_new_obs
        self.unique_ids = np.concatenate((self.unique_ids, new_ids))

        new_states = np.zeros((n_new_obs, self.n_states_features))
        new_states[:, :self.n_observed_features] = new_observations
        self.states = np.concatenate((self.states, new_states))
        
        self.states_covariances = np.concatenate(
            (self.states_covariances, new_states_covariances)
        )

        if self.iterative_gate_estimation:
            self.n_counts = np.concatenate((self.n_counts, np.ones(n_new_obs)))
            
            new_m = np.zeros((n_new_obs, self.n_states_features))
            self.m = np.concatenate((self.m, new_m))
            
            new_M = my_einsum(self.H, new_states_covariances, self.H.T) + self.R[None, ...]
            self.M = np.concatenate((self.M, new_M))

    @property
    def n_states(self):
        return len(self.states)
    
    @property
    def search_radii(self):
        if self.iterative_gate_estimation and not(self.predicted_covariances is None):
            if self.gating_covariance == 'predicted':
                covariances = self.predicted_covariances
            elif self.gating_covariance == 'learnt_innovation':
                covariances = self.M / self.n_counts[:,None,None]
            else:
                raise NotImplementedError

            radii = search_radii_func(covariances, self.n_spatial_dims)
            return radii
        else:
            return None


def my_einsum(A,B,C=None):
    if C is None:
        return np.einsum('ij,ljk->lik', A, B)
    else:
        return np.einsum('ij,ljk,km->lim', A, B, C)
    

def my_einsum_general(A,B):
    return np.einsum('lij,ljk->lik', A, B)
               

def predict_func(F, states, states_covariances, Q):
    predicted_states = np.einsum('ij,lj->li',F, states)
    # Increase uncertainty
    predicted_covariances = my_einsum(F, states_covariances, F.T) + Q[None, ...]
    return predicted_states, predicted_covariances


def update_func(new_observations, H, predicted_states, predicted_covariances, R):
    """
    v has shape (dim_obs)
    S has shape (dim_obs, dim_obs)
    K has shape (dim_state, dim_obs)
    """

    # Innovation (additional information brought by new measurement)
    v = new_observations - np.einsum('ij,lj->li', H, predicted_states)       
    # Innovation covariance
    S = my_einsum(H, predicted_covariances, H.T) + R[None, ...]
    
    # Kalman gain (how much we should trust the new info)
    # K = cov H.T S-1 
    K = my_einsum_general(
        predicted_covariances, 
        my_einsum(H.T, np.linalg.pinv(S, hermitian=True))
    )

    states = predicted_states + np.einsum('lij,lj->li', K, v)
    # Decrease uncertainty
    states_covariances = predicted_covariances - np.einsum('lij,ljk,lmk->lim', K, S, K) # the transpose is done in the indices

    return states, states_covariances, v, S, K


def update_gate_estimation_func(K, v, n_counts, m, M, n_observed_features):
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

    # K@v
    delta = np.einsum('lij,lj->li', K, v)
    #? When performing the backward pass, do we reset the count ?
    #? -> No, this is why PMMS was robust
    n_counts += 1
    
    m = m + (delta - m) / n_counts[:,None]
    diff = delta - m # store value for efficiency
    
    #! For now, use only the projection on the observed features
    #! (this is equivalent to the projection HSH.T)
    M = M + np.einsum('li,lj->lij',diff,diff)[..., :n_observed_features, :n_observed_features]

    return n_counts, m, M


def search_radii_func(covariances, n_spatial_dims):
    average_variances = np.einsum(
        'lii->l', 
        covariances[:,:n_spatial_dims, :n_spatial_dims]
    ) / n_spatial_dims
            
    return 3 * np.sqrt(average_variances)

    