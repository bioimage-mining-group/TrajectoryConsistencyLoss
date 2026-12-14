from pathlib import Path
import numpy as np

from external.teflon_tracker.matrix_builder import (
    build_transition_matrix, 
    build_observation_matrix, 
    build_transition_covariance_matrix
)
from  external.teflon_tracker.euclidean_tracker_pmms import Tracker

# --- Données ---
DATA_DIR = Path("/data2/sophie/datas")  # adapte à ton vrai chemin

DATASETS = {
    "GOWT1": {
        "01": DATA_DIR / "Fluo-N2DH-GOWT1" / "01",
        "02": DATA_DIR / "Fluo-N2DH-GOWT1" / "02",
        "03": DATA_DIR / "Fluo-N2DH-GOWT1" / "03",
        "04": DATA_DIR / "Fluo-N2DH-GOWT1" / "04",
    },
    "Hela": {
        "01": DATA_DIR / "Fluo-N2DL-HeLa" / "01",
        "02": DATA_DIR / "Fluo-N2DL-HeLa" / "02",
    },
    "PHC": {
        "01": DATA_DIR / "PhC-C2DH-U373" / "01",
        "02": DATA_DIR / "PhC-C2DH-U373" / "02",
    },
    "simu": {
    "01": DATA_DIR / "simulations" / "01",
    "02": DATA_DIR / "simulations" / "02",
    "03": DATA_DIR / "simulations" / "03",
    "04": DATA_DIR / "simulations" / "04",
    "05": DATA_DIR / "simulations" / "05",
    },
}


# --- Sorties ---
RESULTS_DIR = Path("/data2/sophie/results")

# --- Hyperparamètres fixés (pas tunés) ---
SEED = 42
BATCH_SIZE = 4
DT = 1
IOU_THRESHOLDS = np.arange(0.0, 0.96, 0.05) 


KALMAN_PARAMS = {
    "GOWT1": { "brownian":{
        "F": [[1,0,0], [0,1,0], [0,0,1]],
        "H": [[1,0,0], [0,1,0], [0,0,1]],
         },
        "directed":{
        "F": [[1,0,DT,0,0], [0,1,0,1,0], [0,0,DT,0,0], [0,0,0,1,0], [0,0,0,0,1]],
        "H": [[1,0,0,0,0], [0,1,0,0,0], [0,0,0,0,1]],
        }
        },
    "Hela": {"brownian":{
        "F": [[1,0,0], [0,1,0], [0,0,1]],
        "H": [[1,0,0], [0,1,0], [0,0,1]], 
        "R" : [[0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 158.386]],
        },
        "directed":{
        "F": [[1,0,DT,0,0], [0,1,0,DT,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1]],
        "H": [[1,0,0,0,0], [0,1,0,0,0], [0,0,0,0,1]], 
        "R" : [[0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 158.386]],
        }
    },
    "PHC": {"brownian":{
        "F": [[1,0,0], [0,1,0], [0,0,1]],
        "H": [[1,0,0], [0,1,0], [0,0,1]], },
        "directed":{
        "F": [[1,0, DT,0,0], [0,1, 0, DT,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1]],
        "H": [[1,0,0,0,0], [0,1,0,0,0], [0,0,0,0,1]] }
        },
    "simu": {"brownian":{
        "F": [[1,0,0], [0,1,0], [0,0,1]],
        "H": [[1,0,0], [0,1,0], [0,0,1]],
        "R" : [[0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 158.386]],
          },
        
        "directed":{
        "F": [[1,0, DT,0,0], [0,1, 0, DT,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1]],
        "H": [[1,0,0,0,0], [0,1,0,0,0], [0,0,0,0,1]],
        "R" : [[0.01, 0., 0.], [0., 0.01, 0.], [0., 0., 158.386]], }
        },
}


MASQUE_Q_R = {"brownian" :{
                "Q": [[1, 0, 0],[0, 1, 0],[0, 0, 1]],
                "R" :[[1, 0, 0],[0, 1, 0],[0, 0, 1]]},
            "directed" :{
                "Q": [[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [1,  0,    1,   0,   0],[0,    1,  0,   1,   0],[0,    0,    0,   0,   1]],
                "R" :[[1, 0, 0],[0, 1, 0],[0, 0, 1]]},

            # "directed" :{
            # "Q": [[1, 0, 1, 0, 0, 0], [0, 1, 0, 1, 0, 0], [1,  0,    1,   0,   0,  0],[0,    1,  0,   1,   0, 0],[0,    0,    0,   0,   1, 1], [0,    0,    0,   0,   1,  1]],
            # "R" :[[1, 0, 0],[0, 1, 0],[0, 0, 1]]},

               } 

NORM_CELLPOSE = {
    "normalize": True,
    "percentile": (1.0, 99.0),   # None vaut (1,99) par défaut, sois explicite
    "invert": False,
    "norm3D": False,
}

def get_kalman_params(dataset: str, model:str) -> dict:
    if dataset not in KALMAN_PARAMS:
        raise KeyError(f"Pas de paramètres Kalman pour '{dataset}'. "
                       f"Disponibles: {list(KALMAN_PARAMS)}")
    if model not in KALMAN_PARAMS[dataset]:
        raise KeyError(f"Pas de le modele {model} pour '{dataset}'. "
                        f"Disponibles: {list(KALMAN_PARAMS[dataset])}")
    return KALMAN_PARAMS[dataset][model]



obs_noise = 1.5
trans_noise = 5
init_cov = obs_noise**2

### TRANSITION MATRICES
transition_matrix_brownian = build_transition_matrix(
    dynamics_models=['brownian']*2,
    n_states_features=2,
    n_observed_features=2,
)

transition_matrices = [transition_matrix_brownian]
###

### OBSERVATION MATRICES
observation_matrix_brownian = build_observation_matrix(
    n_states_features=2,
    n_observed_features=2,
)


observation_matrices = [observation_matrix_brownian]
###

### TRANSITION COVARIANCE MATRICES
transition_std_vector = [trans_noise] * 2
transition_covariance_matrix_brownian = build_transition_covariance_matrix(
    transition_std_vector= transition_std_vector,
    dynamics_models=['brownian']*2,
    n_states_features=2,
    n_observed_features=2,
)


transition_covariance_matrices = [transition_covariance_matrix_brownian]
### OBSERVATION COVARIANCE MATRICES
observation_std_vector = [obs_noise] * 2
observation_covariance_matrix_brownian = np.diag(observation_std_vector) ** 2
observation_covariance_matrices = [observation_covariance_matrix_brownian]
###

### INITIAL COVARIANCE MATRICES
states_initial_covariance_brownian = np.diag([init_cov]*2)
states_initial_covariances = [states_initial_covariance_brownian]

tracker_pmms = Tracker(
    n_spatial_dims=2,
    n_observed_features=2,

    transition_matrices=transition_matrices,
    observation_matrices=observation_matrices,
    transition_covariance_matrices=transition_covariance_matrices,
    observation_covariance_matrices=observation_covariance_matrices,
    list_states_initial_covariance=states_initial_covariances,

    max_global_gating_distance=6 * trans_noise,
    search_radii_multiplier=3,

    iterative_gate_estimation=False,
    multiprocessing=False,
    progress_bars=False,
    new_kf_model_ind = 0,
    true_fusion_update = False,
)

################# tracker simulation


### TRACKING
init_cov = 9

### TRANSITION MATRICES
transition_matrix_brownian = build_transition_matrix(
    dynamics_models=['directed']*2,
    n_states_features=4,
    n_observed_features=2,
)

print(transition_matrix_brownian)

transition_matrices = [transition_matrix_brownian]
###

### OBSERVATION MATRICES
observation_matrix_brownian = build_observation_matrix(
    n_states_features=4,
    n_observed_features=2,
)

observation_matrices = [observation_matrix_brownian]
###

### TRANSITION COVARIANCE MATRICES
transition_std_vector = [trans_noise] * 2
transition_covariance_matrix_brownian = build_transition_covariance_matrix(
    transition_std_vector= transition_std_vector,
    dynamics_models=['directed']*2,
    n_states_features=4,
    n_observed_features=2,
)


transition_covariance_matrices = [transition_covariance_matrix_brownian]
###

### OBSERVATION COVARIANCE MATRICES
observation_std_vector = [obs_noise] * 2
observation_covariance_matrix_brownian = np.diag(observation_std_vector) ** 2
observation_covariance_matrices = [observation_covariance_matrix_brownian]
###



### INITIAL COVARIANCE MATRICES
states_initial_covariance_brownian = np.diag([init_cov]*4)
states_initial_covariances = [states_initial_covariance_brownian]


tracker_pmms_simulator = Tracker(
    n_spatial_dims=2,
    n_observed_features=2,

    transition_matrices=transition_matrices,
    observation_matrices=observation_matrices,
    transition_covariance_matrices=transition_covariance_matrices,
    observation_covariance_matrices=observation_covariance_matrices,
    list_states_initial_covariance=states_initial_covariances,

    max_global_gating_distance=6 * trans_noise,
    search_radii_multiplier=3,

    iterative_gate_estimation=False,
    multiprocessing=False,
    progress_bars=False,
    
    new_kf_model_ind = 0,
    true_fusion_update = False,
)


############## figures

COLOR_PRE = "#A6C8E0"   # bleu clair = avant
COLOR_FT  = "#2E5F8A"   # bleu foncé = après (le résultat, mis en valeur)

METHOD_LABELS = {
    "cellpose_finetune": "Trajectory-based TC finetuning",
    "cellpose_temporal_consistency": "Overlap-based TC finetuning ",
    "mean_teacher": "Mean Teacher",
    "supervised_finetune": "Supervised fine-tuning",
}