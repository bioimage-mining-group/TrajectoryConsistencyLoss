import numpy as np

class KalmanFilter():

    def __init__(self, 
                 transition_matrix, observation_matrix,
                 transition_covariance, observation_covariance,
                 n_spatial_dims: int,
                 index: int = 0,
                 iterative_gate_estimation: bool = False,
                 gating_covariance: str = 'predicted'):
        
        '''
        Args:
            transition matrix: Numpy array of shape (state_dim, state_dim)
            observation matrix: Numpy array of shape (obs_dim, state_dim)
            transition_covariance: Numpy array of shape (state_dim, state_dim)
            observation_covariance: Numpy array of shape (obs_dim, obs_dim)
            precompute:
            index:

        Returns: 
        '''
        
        self.F = transition_matrix
        self.H = observation_matrix
        self.Q = transition_covariance
        self.R = observation_covariance

        self.n_observed_features, self.n_states_features = observation_matrix.shape
        self.n_spatial_dims = n_spatial_dims

        self._index = index

        self.iterative_gate_estimation = iterative_gate_estimation
        self.gating_covariance = gating_covariance

        self.trackability = None

    def initialize_state(self, state, state_covariance=None):

        self.old_state = state
        self.state = state

        self.old_state_covariance = state_covariance
        self.state_covariance = state_covariance
        
        self.predicted_state = None
        self.predicted_covariance = None

        if self.iterative_gate_estimation:
            self.n_count = 1
            self.m = np.zeros((self.n_states_features, 1))
            # self.M = np.zeros((self.n_states_features, self.n_states_features))
            self.M = self.H @ self.state_covariance @ self.H.T + self.R


    def predict(self):
        self.predicted_state = self.F @ self.state
        # Increase uncertainty
        self.predicted_covariance = self.F @ self.state_covariance @ self.F.T + self.Q 

        return self.predicted_state, self.predicted_covariance

    def update(self, new_observation):
        """
        v has shape (dim_obs)
        S has shape (dim_obs, dim_obs)
        K has shape (dim_state, dim_obs)
        """
        # Innovation (additional information brought by new measurement)
        self.v = new_observation - self.H @ self.predicted_state        
        # Innovation covariance
        self.S = self.H @ self.predicted_covariance @ self.H.T + self.R 
        
        # Kalman gain (how much we should trust the new info)
        # self.K = self.state_covariance @ self.H.T @ np.linalg.inv(S)
        self.K = self.predicted_covariance @ self.H.T @ np.linalg.pinv(self.S, hermitian=True)

        self.old_state = self.state
        self.state = self.predicted_state + self.K @ self.v
        # Decrease uncertainty
        # self.state_covariance = (self.I - K @ self.H) @ self.state_covariance
        self.old_state_covariance = self.state_covariance
        self.state_covariance = self.predicted_covariance - self.K @ self.S @ self.K.T

        if self.iterative_gate_estimation:
            self.__update_gate_estimation(self.K, self.v)

        return self.state, self.state_covariance


    @property
    def index(self):
        return self._index
    
    @property
    def search_radius(self):

        if self.iterative_gate_estimation and not(self.predicted_covariance is None):

            if self.gating_covariance == 'predicted':
                covariance = self.predicted_covariance
            elif self.gating_covariance == 'learnt_innovation':
                covariance = self.M / self.n_count
            
            average_variance = np.trace(
                covariance[:self.n_spatial_dims, :self.n_spatial_dims]
            ) / self.n_spatial_dims
            
            return 3 * np.sqrt(average_variance)
        
        else:
            return None


    
    def __update_gate_estimation(self, K, v):
        """
        See "Piecewise-Stationary Motion Modeling and Iterative Smoothing 
        to Track Heterogeneous Particle Motions in Dense Environments", 
        equation (3.19)

        delta has shape (dim_state, 1)
        m has shape (dim_state, 1)
        M (dim_obs, dim_obs)
        """

        delta = (K @ v).reshape(-1, 1)
        #? When performing the backward pass, do we reset the count ?
        self.n_count += 1
        
        self.m = self.m + (delta - self.m) / self.n_count
        diff = delta - self.m # store value for efficiency
        
        #! For now, use only the spatial dimensions
        #! (this equivalent to the projection HSH.T)
        # self.M = self.M + np.multiply(diff, diff.T)[:self.n_spatial_dims, :self.n_spatial_dims]
        self.M = self.M + np.multiply(diff, diff.T)[:self.n_observed_features, :self.n_observed_features]

# if __name__ == '__main__':

#     kalman_filter = KalmanFilter(
#         transition_matrix=np.array([[1, 1], [0, 1]]),
#         observation_matrix=np.array([[1, 0]]),
#         transition_covariance=np.array([[1, 0], [0, 1]]),
#         observation_covariance=np.eye(1),
#         index=0
#     )      

#     kalman_filter.initialize_state(
#         state=np.array([1, -1]),
#         state_covariance=np.array([[0.1, 0.01], [0.01, 0.1]])
#     )

#     kalman_filter.predict()
#     kalman_filter.update(np.array([1]))

 



    