import numpy as np
from skimage.metrics import contingency_table
from config import IOU_THRESHOLDS
from stardist.matching import matching 




def evaluate_detection(pred_instances: list[np.ndarray],
                          gt_instances: list[np.ndarray]) -> dict:
    f1_AP = []
    rappel_AP = []
    for seuil in IOU_THRESHOLDS:
        f1_per_image = []
        rappel_per_image = []
        for gt, pred in zip(gt_instances, pred_instances):
            if gt.max() == 0 and pred.max() == 0:
                continue  
            m = matching(gt, pred, thresh=seuil)
            recall =  m.tp / (m.tp + m.fn)
            f1 =  2 * m.tp / (2 * m.tp + m.fn + m.fp)
            rappel_per_image.append(recall)
            f1_per_image.append(f1)

        f1_AP.append(round(np.array(f1_per_image).mean(), 3))
        rappel_AP.append(round(np.array(rappel_per_image).mean(), 3))

    return {"thresholds": [round(float(t), 2) for t in IOU_THRESHOLDS], 
            "F1 thresholds" : [a.item() for a in f1_AP],
            "rappel thresholds" : [a.item() for a in rappel_AP],
            }


# ---------------------------------------------------------------- SEG
def evaluate_segmentation(pred_instances: list[np.ndarray],
                          gt_instances: list[np.ndarray], return_per_cell: bool = False) -> dict:

    """SEG CTC : pour chaque cellule GT, IoU avec la prédiction la plus recouvrante.

    GT sans prédiction qui la recouvre → IoU = 0.
    """
    per_cell = {}
    ious = []
    for f, (pred, gt) in enumerate(zip(pred_instances, gt_instances)):
        if gt.max() == 0:
            continue
        # matrice d'intersection par paires d'instances (via confusion 2D)
        ct = contingency_table(gt, pred)
        gt_areas = np.bincount(gt.ravel(), minlength=int(gt.max()) + 1)
        pred_areas = np.bincount(pred.ravel(), minlength=int(pred.max()) + 1)

        for gg in range(1, gt.max() + 1):
            if gt_areas[gg] == 0:
                continue

            # Intersections entre la cellule GT et toutes les cellules prédites
            intersections = np.asarray(ct[gg, 1:].toarray()).ravel()
            areas_pred = pred_areas[1:]

            # Calcul des unions
            unions = gt_areas[gg] + areas_pred - intersections

            # IoU avec chaque cellule prédite
            ious_candidates = intersections / np.maximum(unions, 1)

            # Meilleure IoU
            best_iou = np.max(ious_candidates) if ious_candidates.size else 0.0

            ious.append(float(best_iou))
            per_cell[(f, int(gg))] = best_iou

    result = {
        "seg_mean_iou": float(np.mean(ious)) if ious else 0.0,
        "seg_std_iou": float(np.std(ious)) if ious else 0.0,
        "seg_n_cells": len(ious),
    }

    if return_per_cell:
        result["per_cell"] = per_cell

    return result


def _metrics_on(preds, gts) -> dict:
    m = {}
    m.update(evaluate_detection(preds, gts))
    m.update(evaluate_segmentation(preds, gts))
    return m


def evaluate_run(preds: list[np.ndarray],
                 gts: list[np.ndarray],test_idx :list[int]) -> dict:
    """Charge les prédictions + GT et retourne {'all': ..., 'test': ...}."""

    metrics = {
        "all":  _metrics_on(preds, gts),
        "test": _metrics_on(preds[min(test_idx): ], gts[min(test_idx):])
    }

    return metrics
