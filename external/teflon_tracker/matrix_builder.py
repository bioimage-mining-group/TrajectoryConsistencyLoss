import numpy as np 



def build_transition_matrix(
    dynamics_models, n_states_features, n_observed_features
):

    # identity matrix for brownian and directed motion
    base_transition_matrix = np.eye(n_states_features)

    # add special entries for directed motion
    inds_directed = [
        i for i, model in enumerate(dynamics_models) if model == "directed"
    ]
    inds_directed_inv = [
        i for i, model in enumerate(dynamics_models) if model == "directed_inv"
    ]

    for i, ind_directed in enumerate(inds_directed):
        base_transition_matrix[ind_directed, n_observed_features + i] = 1
    for i, ind_directed_inv in enumerate(inds_directed_inv):
        base_transition_matrix[ind_directed_inv, n_observed_features + i] = -1

    return base_transition_matrix

def build_observation_matrix(n_states_features, n_observed_features):

    base_observation_matrix = np.zeros((n_observed_features, n_states_features))
    base_observation_matrix[
        (range(n_observed_features), range(n_observed_features))
    ] = 1

    return base_observation_matrix

def build_transition_covariance_matrix(
    transition_std_vector,
    dynamics_models,
    n_states_features,
    n_observed_features,
):

    transition_covariance_matrix = np.zeros((n_states_features, n_states_features))

    counter_directed = 0

    for ind_feature, (model, transition_std) in enumerate(
        zip(dynamics_models, transition_std_vector)
    ):

        if model == "brownian":
            transition_covariance_matrix[ind_feature, ind_feature] = (
                transition_std**2
            )

        elif model == "directed":

            shifted_index = n_observed_features + counter_directed

            transition_covariance_matrix[ind_feature, ind_feature] = (
                1 / 3 * transition_std**2
            )
            transition_covariance_matrix[ind_feature, shifted_index] = (
                1 / 2 * transition_std**2
            )
            transition_covariance_matrix[shifted_index, ind_feature] = (
                1 / 2 * transition_std**2
            )
            transition_covariance_matrix[shifted_index, shifted_index] = (
                1 * transition_std**2
            )

            counter_directed += 1

    return transition_covariance_matrix