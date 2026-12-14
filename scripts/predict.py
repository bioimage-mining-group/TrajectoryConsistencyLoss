# predict_cellpose.py
import argparse
import json
from pathlib import Path
from src.nn_utils.torch_kalman import TorchBatchKalmanFilter

import numpy as np
import tifffile as tiff
import torch
from PIL import Image
from cellpose import models, io as cp_io
from src.nn_utils.cell_pose_finetune_model import CellPoseLikelihoodCriteria
from config import DATASETS, RESULTS_DIR
from src.evaluate import evaluate_run
from src.utils import *
from comparison_methods.temporal_consistency_model import TemporalConsistencyModule
cp_io.logger_setup()




def inference_instance_dataset(model, image_files, cellprob_treshold = 0, flow_threshold = 0.4):
    # instance_tif, mask_tif, distance_tif = [], [], []
    instances_list = []
    flows_rgb_list = []
    dP_list = []
    cellprob_list = []
    styles_list = []
    for path in image_files:
            img = load_image(path).astype(np.float32)
            instances, flows, styles = model.eval(
                img,
                channels=[0, 0],
                normalize=False,
                invert=False,
                cellprob_threshold=cellprob_treshold,
                flow_threshold=flow_threshold,
                min_size=5,
                compute_masks=True,
                rescale=1.0,
            )

    
            instances_list.append(instances)
            flows_rgb_list.append(flows[0])
            dP_list.append(flows[1])
            cellprob_list.append(flows[2])
            styles_list.append(styles)

    return instances_list, flows_rgb_list, dP_list, cellprob_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="GOWT1", choices=list(DATASETS.keys()))
    parser.add_argument("--seq", default="02", choices=["01", "02", "03", "04", "05"])
    parser.add_argument("--mode", default="pretrain", choices=["cellpose_supervised", "cellpose_temporal_consistency", "cellpose", "cellpose_finetune"])
    parser.add_argument("--model-type", default="nuclei", choices=["cyto3", "nuclei"])    
    parser.add_argument("--run-id", type=int, default=1, help="numéro d'entraînement (ex: 3)")
    parser.add_argument("--cellprob-threshold", type=float, default=0.0)
    parser.add_argument("--flow-threshold", type=float, default=0.4)
    parser.add_argument("--shift", action="store_true")
    args = parser.parse_args()

    seq_dir = Path(DATASETS[args.dataset][args.seq])
    model_dir = RESULTS_DIR / args.dataset / args.mode/ f"{args.run_id:03d}"
    predict_dir = make_result_dir(model_dir, f"{args.dataset}_{args.seq}")


    if args.model_type == "cyto3":
        diam_cells = "30.0"
    elif args.model_type == "nuclei":
        diam_cells = "17.0"
    image_dir = seq_dir / f"cellpose_preprocessed_{diam_cells}" / "images"
    gt_path = seq_dir / f"cellpose_preprocessed_{diam_cells}" / "gt_instances" / "label_tot.tif"

    if args.shift :
        image_dir = seq_dir / f"cellpose_preprocessed_{diam_cells}_shift" / "images"
        gt_path = seq_dir / f"cellpose_preprocessed_{diam_cells}_shift" / "gt_instances" / "label_tot.tif"
        
    # Évaluation
    gt = tiff.imread(gt_path)
    image_files = sorted(image_dir.glob("image_time_*.tif"))
    if args.shift :
        gt = gt[:61]
        image_files = image_files[:61]

    test_idx = list(range(len(image_files)))
    print(f"Dataset : {args.dataset}/{args.seq}")
    print(f"Modèle : {args.model_type}")
    print(f"Nombre d'images : {len(image_files)}")

    model_check = model_dir/ "final_model_weights.ckpt"

    if args.mode == "cellpose":
        model = models.CellposeModel(
        gpu=torch.cuda.is_available(),
        pretrained_model=args.model_type,
    )
    elif args.mode == "cellpose_finetune":
        base = models.CellposeModel(
        gpu=torch.cuda.is_available(),
        pretrained_model=args.model_type,)
        model_check = model_dir/ "final_model_weights.ckpt"
        model_base = CellPoseLikelihoodCriteria.load_from_checkpoint( model_check, kalman_filter=TorchBatchKalmanFilter(), model=base, lr=1e-2, strict=False)
        model = model_base.model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.net.to(device)

    elif args.mode == "cellpose_supervised":
        base = models.CellposeModel(
            gpu=torch.cuda.is_available(),
            pretrained_model=args.model_type,
        )

        state_dict = torch.load(
            model_check,
            map_location="cpu",
            weights_only=True
        )

        base.net.load_state_dict(state_dict)
        base.net.eval()

        model = base
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.net.to(device)
        
    else: 
        base = models.CellposeModel(
                gpu=torch.cuda.is_available(),
                pretrained_model=args.model_type,
            )
        model_check = model_dir/ "final_model_weights.ckpt"
        model_base = TemporalConsistencyModule.load_from_checkpoint( model_check, model=base, lr=1e-2, strict=False)
        model = model_base.model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.net.to(device)



    instances_list, flows_rgb_list, dP_list, cellprob_list = inference_instance_dataset(model, image_files, args.cellprob_threshold, args.flow_threshold)

    # Sauvegarde des sorties natives
    tiff.imwrite(
        predict_dir / "instance_segmentation.tif",
        np.stack(instances_list).astype(np.uint16),
        imagej=True,
    )

    tiff.imwrite(
        predict_dir / "flows_rgb.tif",
        np.stack(flows_rgb_list).astype(np.uint8),
        imagej=True,
    )

    tiff.imwrite(
        predict_dir / "flows.tif",
        np.stack(dP_list).astype(np.float32),
    )

    tiff.imwrite(
        predict_dir / "cellprob.tif",
        np.stack(cellprob_list).astype(np.float32),
    )

    # np.save(predict_dir / "styles.npy", np.stack(styles_list))



    print(f"Frames prédites : {len(instances_list)}")
    print(f"Frames GT : {len(gt)}")
    metrics = {}
    metrics = evaluate_run(instances_list, gt, test_idx)
    print(metrics)

    # Configuration et métriques
    config_path = model_dir / "config.json"
    data = json.loads(config_path.read_text()) if config_path.exists() else {}

    data.update({
        f"{args.dataset}_{args.seq}": metrics,
        "cellpose_config": {
            "model_type": args.model_type,
            "cellprob_threshold": args.cellprob_threshold,
            "flow_threshold": args.flow_threshold,
        },
    })

    config_path.write_text(json.dumps(data, indent=4))


if __name__ == "__main__":
    main()