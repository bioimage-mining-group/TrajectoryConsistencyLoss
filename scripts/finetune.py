import argparse
import json
from pathlib import Path
from lightning.pytorch.loggers import TensorBoardLogger
import lightning as pl
import numpy as np
import torch
from torchvision import transforms
import os
from src.callbacks import VisualizationCallback

from config import DATASETS, RESULTS_DIR, TARGET_DIAMETER, get_kalman_params
from src.utils import load_image, make_run_dir
from src.datasets import FixedBlockDataset, FixedBlockDataModule
from src.models.trajectory_consistency_model import TrajectoryConsistencyModel
from src.models.kalman_filter import TorchBatchKalmanFilter
from config import tracker_pmms, MASQUE_Q_R
from src.estimate_motion_parameters import estimate_covariances
from cellpose import models
import gc

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

def get_parser():
    parser = argparse.ArgumentParser(
        description="Unsupervised fine-tuning using trajectory-based temporal consistency."
    )

    parser.add_argument(
        "--dataset", default="GOWT1", choices=list(DATASETS.keys()),
        help="Dataset used for fine-tuning."
    )

    parser.add_argument(
        "--seq", nargs="+", default=["02"],
        choices=["01", "02", "03", "04", "05"],
        help="Sequences used for fine-tuning."
    )

    parser.add_argument(
        "--pretrained", type=str, default="nuclei",
        choices=["cyto3", "nuclei"],
        help="Pretrained Cellpose model."
    )

    parser.add_argument(
        "--stride", type=int, default=20,
        help="Temporal stride between consecutive sequence windows."
    )

    parser.add_argument(
        "--lr", type=float, default=1e-5,
        help="Learning rate."
    )

    parser.add_argument(
        "--seq-length", type=int, default=20,
        help="Number of consecutive frames in each temporal window."
    )

    parser.add_argument(
        "--max-epochs", type=int, default=30,
        help="Maximum number of fine-tuning epochs."
    )

    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Number of samples per training batch."
    )

    parser.add_argument(
        "--kalman-model", default="brownian",
        choices=["brownian", "directed"],
        help="Motion model used to evaluate trajectory consistency."
    )

    parser.add_argument(
        "--flow-loss", action="store_true",
        help="Enable trajectory consistency loss using flow-based centroid extraction."
    )

    parser.add_argument(
        "--prob-loss", action="store_true",
        help="Enable trajectory consistency loss using probability-based centroid extraction."
    )

    parser.add_argument(
        "--w-kalman", type=float, nargs=3,
        default=[1.0, 1.0, 0.0],
        help="Weights of the Kalman loss for the x-coordinate, y-coordinate and cell area."
    )

    return parser


def main():
    gc.collect()
    torch.cuda.empty_cache()
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ['TORCH_USE_CUDA_DSA'] = "1"
    args = get_parser().parse_args()

    if not (args.flow_loss or args.prob_loss):
        args.error(
            "At least one loss must be enabled: --flow-loss or --prob-loss."
        )


    run_dir = make_run_dir(f"{args.dataset}/cellpose_finetune", RESULTS_DIR)


    # --- device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("medium")

    # --- 1. données : split temporel + troncature au bloc complet ---
    diam_cells = TARGET_DIAMETER[args.pretrained]

    img_seq_list, gt_seq_list = [], []
    for seq in args.seq :
        seq_dir = Path(DATASETS[args.dataset][seq])
        image_files = sorted((seq_dir / f"cellpose_preprocessed_{diam_cells}" / "images").glob("image_time_*.tif"))


        trainval_idx = image_files

        # jeter les frames qui débordent du dernier bloc complet
        n_train_blocks = len(trainval_idx) // args.seq_length
        n_train_frames = n_train_blocks * args.seq_length
        train_files = image_files[:n_train_frames]

        images, gts = [], []
        for i, f in enumerate(train_files):
            img = load_image(f)
            images.append(img)
            gts.append(np.zeros_like(img))          # dummy GT (auto-supervisé)
        img_seq_list.append(images)
        gt_seq_list.append(gts)

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = FixedBlockDataset(img_lists=img_seq_list, gt_lists=gt_seq_list,
                                sequence_length=args.seq_length,
                                transform=transform, target_transform=transform, stride=args.stride)
    data_module = FixedBlockDataModule(dataset, batch_size=args.batch_size, num_workers=1)


    print(f"taille dataset : {len(dataset)} blocs")

    # --- 2. modèle : UNet pré-entraîné + criteria Kalman ---
    total_steps = len(dataset) * args.max_epochs


    cellpose = models.CellposeModel(
            gpu=torch.cuda.is_available(),
            pretrained_model=args.pretrained,
        )

    # --- 3. Kalman (constantes physiques, dependante du dataset) ---
    kp = get_kalman_params(args.dataset, args.kalman_model)
    print(kp)
    F = torch.tensor(kp["F"], dtype=torch.float32)
    H = torch.tensor(kp["H"], dtype=torch.float32)

    pretrain_seq = "01"

    Q, R = estimate_covariances(cellpose, args.dataset, pretrain_seq, F, args.kalman_model, pretrained_model=args.pretrained)
    # masquer les covariances
    Q = Q * np.array(MASQUE_Q_R[args.kalman_model]["Q"])
    R = R * np.array(MASQUE_Q_R[args.kalman_model]["R"])


    kalman_filter = TorchBatchKalmanFilter(F, H, Q, R, model_type= args.kalman_model, device=device)
    np.set_printoptions(precision=3, suppress=True)

    if args.pretrained == "cyto3":
        diam_cells_flow = 60
    elif args.pretrained == "nuclei":   
        diam_cells_flow = 20 


    finetuned_model = TrajectoryConsistencyModel(
    model= cellpose, kalman_filter=kalman_filter, cell_diam=diam_cells_flow, lr=args.lr,
    total_iters=total_steps, batch_size=args.batch_size, weights_kalman_loss=tuple(args.w_kalman), 
    teflon_tracker=tracker_pmms, flow_loss=args.flow_loss, prob_loss=args.prob_loss)


    # --- 4. training ---
    callback = VisualizationCallback(save_dir = run_dir /"visualisation")
    logger=TensorBoardLogger(save_dir=str(run_dir), name="", version = ""),
    trainer = pl.Trainer(max_epochs=args.max_epochs,
                            logger=logger,
                            log_every_n_steps=1,
                            enable_progress_bar=True, callbacks = callback,
                        )   
    trainer.fit(finetuned_model, datamodule=data_module)

    trainer.save_checkpoint(run_dir / "final_model_weights.ckpt")
    torch.save(callback, run_dir / "multicell_cb.pt")

    # --- 5. config.json (source de vérité pour predict/evaluate) ---
    config = {
        "dataset": args.dataset, "sequence": list(args.seq),
        "n_train_frames": n_train_frames, "seq_length": args.seq_length,
        "pretrained_model": args.pretrained,
        "lr": args.lr, "stride":args.stride,
        "batch_size": args.batch_size, "max_epochs": args.max_epochs,
        "weights_kalman_loss": list(args.w_kalman),
        "Kalman_filter":str(kp),
        "calculated Q": str(Q), 
        "calculated R": str(R), 
        "flow_loss": args.flow_loss,
        "prob_loss": args.prob_loss,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"run → {run_dir}")

if __name__ == "__main__":
    main()
