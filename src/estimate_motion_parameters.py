import numpy as np
from pathlib import Path 
from config import DATASETS, tracker_pmms, DT, tracker_pmms_simulator
import tifffile as tiff
from skimage.measure import regionprops
from src.utils import *
import torch
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
from cellpose_predict import inference_instance_dataset
from cellpose import models, io as cp_io

def centroids_from_stack(stack):
    """(T, H, W) → liste de (n, 2) centroïdes (y, x) par frame."""
    return [np.array([r.centroid for r in regionprops(m)], dtype=np.float32)
            for m in stack]


def areas_for_tracks(tracks: np.ndarray, stack: np.ndarray) -> np.ndarray:
    """
    Récupère l'aire de chaque point de track depuis les masques.
    tracks : (n, 4) au format Napari [track_id, frame, y, x]
    stack  : (T, H, W) masques d'instances

    Convention interne :
        x = ligne   = première dimension spatiale
        y = colonne = deuxième dimension spatiale

    retour : (n, 5) [track_id, frame, x, y, area]
    """

    areas = np.zeros(len(tracks), dtype=np.float32)
    tracks_xy = np.zeros((len(tracks), 5), dtype=np.float32)

    for i, (tid, t, x_napari, y_napari) in enumerate(tracks):

        # Conversion Napari [y, x] → notre convention [x, y]
        x = int(round(x_napari))
        y = int(round(y_napari))

        if 0 <= x < stack.shape[1] and 0 <= y < stack.shape[2]:
            lbl = stack[int(t), x, y]
            if lbl != 0:
                areas[i] = np.count_nonzero(stack[int(t)] == lbl)

        tracks_xy[i] = [tid, t, x, y, areas[i]]
    return tracks_xy

def observations_from_stack(stack):
    """
    Retourne une liste de tableaux [x, y, area].
    """

    observations = []
    for mask in stack:
        obs = []
        for region in regionprops(mask):
            x, y = region.centroid
            area = region.area
            obs.append([x, y, area])
        observations.append(
            np.asarray(obs, dtype=np.float32)
        )

    return observations


def estimate_R(pred_stack, gt_stack, max_dist=20.0):
    """
    pred_stack : liste de tableaux [x, y, area], un tableau par frame
    gt_stack   : liste de tableaux [x, y, area], un tableau par frame

    Retourne :
        R : covariance 3x3 des erreurs [dx, dy, darea]
    """

    all_errors = []

    for frame_idx, (pred, gt) in enumerate(zip(pred_stack, gt_stack)):

        if len(pred) == 0 or len(gt) == 0:
            continue

        # Appariement uniquement avec x,y
        D = cdist(pred[:, :2], gt[:, :2])
        rows, cols = linear_sum_assignment(D)

        # On garde les appariements suffisamment proches
        keep = D[rows, cols] < max_dist

        if not np.any(keep):
            continue

        # Erreurs sur x, y ET area
        errors = pred[rows[keep]] - gt[cols[keep]]
        all_errors.append(errors)

        all_matches = []
        for r, c in zip(rows[keep], cols[keep]):
            all_matches.append({
                "frame": frame_idx,
                "pred_idx": r,
                "gt_idx": c,
                "distance": D[r, c],
                "dx": pred[r, 0] - gt[c, 0],
                "dy": pred[r, 1] - gt[c, 1],
                "darea": pred[r, 2] - gt[c, 2],
            })
    if not all_errors:
        raise ValueError("Aucun appariement valide.")

    # Toutes les erreurs de toutes les frames
    all_errors = np.concatenate(all_errors, axis=0)
    
    # Covariance de [dx, dy, darea]
    R = np.cov(all_errors, rowvar=False)

    # Calcul des distances uniquement sur les positions
    distances = np.linalg.norm(all_errors[:, :2], axis=1)

    order = np.argsort(distances)

    # Conservation des 95 % des observations les plus fiables
    p = 95
    n = int(len(all_errors) * p / 100)

    # Conservation des trois composantes : row, col, area
    selected = all_errors[order[:n]]

    R_filtered = np.cov(selected, rowvar=False)

    print("R_filtered:\n", R_filtered)
    print("Shape:", R_filtered.shape)

    return R_filtered, all_matches

def estimate_Q_brownian(gt_tracks_full):

    increments = []

    for track_id in np.unique(gt_tracks_full[:, 0]):
        track = gt_tracks_full[gt_tracks_full[:, 0] == track_id]
        # remettre dans l'ordre temporel
        track = track[np.argsort(track[:, 1])]
        observations = track[:, 2:5]

        if len(observations) < 2:
            continue
        increments.append(np.diff(observations, axis=0))
    increments = np.concatenate(increments, axis=0)
    return np.cov(increments, rowvar=False)


def estimate_Q_directed(gt_tracks_full, F, window=5):

    residuals = []

    if torch.is_tensor(F):
        F = F.detach().cpu().numpy()

    F = np.asarray(F, dtype=np.float64)

    assert window >= 3 and window % 2 == 1
    half = window // 2

    # Temps centrés autour de t
    times = np.arange(-half, half + 1) * DT

    for track_id in np.unique(gt_tracks_full[:, 0]):

        track = gt_tracks_full[gt_tracks_full[:, 0] == track_id]
        track = track[np.argsort(track[:, 1])]
        obs = track[:, 2:5]

        if len(obs) < window + 1:
            continue

        states = []

        for t in range(half, len(obs) - half):

            positions = obs[t-half:t+half+1, :2]

            # Régression linéaire locale : estimation de vx, vy
            velocity = np.sum(
                times[:, None] * positions, axis=0
            ) / np.sum(times**2)

            states.append([
                obs[t, 0],
                obs[t, 1],
                velocity[0],
                velocity[1],
                obs[t, 2]
            ])

        states = np.asarray(states)

        # Résidus de dynamique
        for t in range(len(states) - 1):
            residual = states[t+1] - F @ states[t]
            residuals.append(residual)

    if len(residuals) < 2:
        raise ValueError("Pas assez de résidus pour estimer Q.")

    residuals = np.asarray(residuals)

    print("Correlation:", np.corrcoef(residuals, rowvar=False))
    print("Mean residuals:", residuals.mean(axis=0))
    print("Std residuals:", residuals.std(axis=0))

    Q = np.cov(residuals, rowvar=False)

    return Q



def estimate_covariances(model, dataset, seq, F, kalman_model = "directed", pretrained_model = "nuclei", shift = False):    
    """
    trajectories : liste de (T, n_obs) — positions mesurées (et aire) par track,
    Retourne (Q, R) cohérents avec la structure de F/H.
    """

    # chargement de la sequence a tester pour evaluer R et Q
    if pretrained_model == "cyto3":
        diam_cells = "30.0"
    elif pretrained_model == "nuclei":
        diam_cells = "17.0"
    # path_cellpose = DATASETS["cellpose"]["01"] / "cellpose_preprocessed_17.0" 
    path_cellpose = DATASETS[dataset][seq] / f"cellpose_preprocessed_{diam_cells}"
    image_files = sorted((path_cellpose / "images").glob("image_time_*.tif"))
    gt_files = sorted((path_cellpose / "gt_instances").glob("gt_time_*.tif"))
    if shift:
        path_cellpose = DATASETS[dataset][seq] / f"cellpose_preprocessed_{diam_cells}_shift"
        image_files = sorted((path_cellpose / "images").glob("image_time_*.tif"))[:61]
        gt_files = sorted((path_cellpose / "gt_instances").glob("gt_time_*.tif"))[:61]

    instances, __, __, __ = inference_instance_dataset(model, image_files=image_files)     

    instances_stack = np.stack(instances)

    gts = []
    for i, gt_f in enumerate(gt_files):
        gt = read_image(gt_f).astype(np.uint16)
        gts.append(gt)

    gts_stack = np.stack(gts)


    # extractions centroides 
    obs_segmentation = observations_from_stack(instances_stack)  
    obs_gt = observations_from_stack(gts_stack) 
    R , all_matches = estimate_R(obs_segmentation, obs_gt)

    gts = []
    for i, gt_f in enumerate(gt_files):
        print(f"loading {gt_f} ...")
        gt = read_image(gt_f).astype(np.uint16)
        gts.append(gt)

    gts_stack = np.stack(gts)



    obs_gt = observations_from_stack(gts_stack) 
    centroids_gt = centroids_from_stack(gts_stack)
    if kalman_model == "brownian":
        gt_tracks = tracker_pmms.track(
        observations=centroids_gt,
        output_in_napari_format=True,
        forward_backward=True,
        )
    else :
        gt_tracks = tracker_pmms_simulator.track(
            observations=centroids_gt,
            output_in_napari_format=True,
            forward_backward=True,
            )
        

    gt_tracks_full = areas_for_tracks(gt_tracks, gts_stack)


    if kalman_model == "brownian" :
        Q = estimate_Q_brownian(gt_tracks_full)
    elif kalman_model == "directed" :
        Q = estimate_Q_directed(gt_tracks_full, F)
    else: 
        raise ValueError("mauvais model kalman choisi")

    return Q, R


