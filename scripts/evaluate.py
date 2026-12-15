import argparse
import json
from pathlib import Path

import tifffile as tiff

from config import DATASETS, RESULTS_DIR, TARGET_DIAMETER
from src.evaluation import evaluate_detection, evaluate_segmentation


def get_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate instance segmentation predictions."
    )

    parser.add_argument(
        "--dataset", default="GOWT1",
        choices=list(DATASETS.keys())
    )

    parser.add_argument(
        "--seq", default="02",
        choices=["01", "02", "03", "04", "05"]
    )

    parser.add_argument(
        "--mode", default="cellpose",
        choices=[
            "cellpose",
            "cellpose_finetune",
            "cellpose_temporal_consistency",
        ]
    )

    parser.add_argument(
        "--model-type", default="nuclei",
        choices=["cyto3", "nuclei"]
    )

    parser.add_argument(
        "--run-id", type=int, default=1,
        help="Training run identifier."
    )

    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    if args.seq not in DATASETS[args.dataset]:
        parser.error(
            f"Sequence {args.seq} is not available for {args.dataset}."
        )

    seq_dir = Path(DATASETS[args.dataset][args.seq])

    model_dir = (
        RESULTS_DIR
        / args.dataset
        / args.mode
        / f"{args.run_id:03d}"
    )

    predict_dir = model_dir / f"{args.dataset}_{args.seq}"

    diam_cells = float(TARGET_DIAMETER[args.model_type])

    gt_path = (
        seq_dir
        / f"cellpose_preprocessed_{diam_cells}"
        / "gt_instances"
        / "label_tot.tif"
    )

    pred_path = predict_dir / "instance_segmentation.tif"

    # --------------------------------------------------------
    # Load predictions and ground truth
    # --------------------------------------------------------

    if not pred_path.is_file():
        raise FileNotFoundError(
            f"Predictions not found: {pred_path}"
        )

    if not gt_path.is_file():
        raise FileNotFoundError(
            f"Ground truth not found: {gt_path}"
        )

    preds = tiff.imread(pred_path)
    gts = tiff.imread(gt_path)

    if preds.shape != gts.shape:
        raise ValueError(
            f"Shape mismatch: predictions {preds.shape}, "
            f"ground truth {gts.shape}."
        )


    print(f"Dataset: {args.dataset}/{args.seq}")
    print(f"Method: {args.mode}")
    print(f"Run ID: {args.run_id}")
    print(f"Number of frames: {len(preds)}")

    # --------------------------------------------------------
    # Compute metrics
    # --------------------------------------------------------

    detection_metrics = evaluate_detection(
        preds,
        gts
    )

    segmentation_metrics = evaluate_segmentation(
        preds,
        gts,
        return_per_cell=True
    )

    per_cell = segmentation_metrics.pop("per_cell")
    
    metrics = {
        "dataset": args.dataset,
        "seq": args.seq,
        "mode": args.mode,
        "model_type": args.model_type,
        "run_id": args.run_id,
        "n_frames": len(preds),
        **detection_metrics,
        **segmentation_metrics,
    }

    # --------------------------------------------------------
    # Save global metrics
    # --------------------------------------------------------

    metrics_path = predict_dir / "metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=4)
    )



    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print(f"Mean IoU: {metrics['seg_mean_iou']:.4f}")
    print(f"Std IoU: {metrics['seg_std_iou']:.4f}")
    print(f"Number of cells: {metrics['seg_n_cells']}")

    print(f"Metrics saved in: {metrics_path}")


if __name__ == "__main__":
    main()