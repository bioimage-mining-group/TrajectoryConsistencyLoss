import argparse
import json
from pathlib import Path
from lightning.pytorch.loggers import TensorBoardLogger
import lightning as pl
import numpy as np
import torch
from torchvision import transforms
import os
from src.nn_utils.callbacks import VisualizationCallback
import matplotlib.pyplot as plt

from config import DATASETS, RESULTS_DIR, get_kalman_params
from src.utils import read_image, make_run_dir
from src.splits import split_frames
from src.nn_utils.datasets import FixedBlockDataset, FixedBlockDataModule
from src.nn_utils.cell_pose_finetune_model import CellPoseLikelihoodCriteria
from src.nn_utils.torch_kalman import TorchBatchKalmanFilter
from config import tracker_pmms, MASQUE_Q_R, tracker_pmms_simulator
from config import SPLIT_RATIO_FINETUNE as SPLIT_RATIO
from src.cellpose_estimate_covariances import estimate_covariances
from cellpose import models
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
import gc
import torch


def get_parser():
      parser = argparse.ArgumentParser(description="Fine-tuning Kalman-loss")
      parser.add_argument("--dataset", default="GOWT1", choices=list(DATASETS.keys()))
      parser.add_argument("--seq", nargs="+", default=["02"], choices=["01", "02","03", "04", "05"])
      parser.add_argument("--pretrained", type=str,default="nuclei", choices=["cyto3", "nuclei"],
                        help="model de cellpose pré-entraîné (ex: cyto3, nuclei)")
      parser.add_argument("--stride", type=int,default=20,
                              help="stride des trajectoires vues par le reseau")
      parser.add_argument("--lr", type=float, default=1e-4)        # ton main : lr = 1e-4
      parser.add_argument("--seq-length", type=int, default=20)    # ton main : seq_length = 20
      parser.add_argument("--max-epochs", type=int, default=30)    # ton main : max_epoch = 30
      parser.add_argument("--batch-size", type=int, default=1)     # ton main : batch_size = 1
      parser.add_argument("--freeze-encoder", action="store_true") # ton main : freeze_encoder = True → passe le flag
      parser.add_argument("--kalman-model", default="brownian", choices=["brownian", "directed"])
    
      parser.add_argument("--flow-loss", action="store_true") # ton main : freeze_encoder = True → passe le flag
      parser.add_argument("--prob-loss", action="store_true") # ton main : freeze_encoder = True → passe le flag
      parser.add_argument("--shift", action="store_true")
    
      parser.add_argument("--w-kalman", type=float, nargs=3,
                        default=[1.0, 1.0, 0.000],
                        help="poids loss Kalman (x, y, area)")


      return parser


def main():
    gc.collect()
    torch.cuda.empty_cache()
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    args = get_parser().parse_args()
    run_dir = make_run_dir(f"{args.dataset}/cellpose_finetune", RESULTS_DIR)
    os.environ['TORCH_USE_CUDA_DSA'] = "1"

    # --- device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("medium")

    # --- 1. données : split temporel + troncature au bloc complet ---
    if args.pretrained == "cyto3":
        diam_cells = "30.0"
    elif args.pretrained == "nuclei":
        diam_cells = "17.0"
    img_seq_list, gt_seq_list = [], []
    for seq in args.seq :
        seq_dir = Path(DATASETS[args.dataset][seq])
        image_files = sorted((seq_dir / f"cellpose_preprocessed_{diam_cells}" / "images").glob("image_time_*.tif"))

        if args.shift:
            image_files = sorted((seq_dir / f"cellpose_preprocessed_{diam_cells}_shift" / "images").glob("image_time_*.tif"))[:61]


        trainval_idx, test_idx = split_frames(len(image_files), SPLIT_RATIO)

        # jeter les frames qui débordent du dernier bloc complet
        n_train_blocks = len(trainval_idx) // args.seq_length
        n_train_frames = n_train_blocks * args.seq_length
        train_files = image_files[:n_train_frames]

        images, gts = [], []
        for i, f in enumerate(train_files):
            img = read_image(f)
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

    pretrain_seq = "02"

    Q, R = estimate_covariances(cellpose, args.dataset, pretrain_seq, F, args.kalman_model, pretrained_model=args.pretrained, shift= args.shift)
    # masquer les covariances
    Q = Q * np.array(MASQUE_Q_R[args.kalman_model]["Q"])
    R = R * np.array(MASQUE_Q_R[args.kalman_model]["R"])

    print("calculate Q:", Q)
    print("calculate R:", R)

    kalman_filter = TorchBatchKalmanFilter(F, H, Q, R, model_type= args.kalman_model, device=device)
    np.set_printoptions(precision=3, suppress=True)

    if args.pretrained == "cyto3":
        diam_cells = 60
    elif args.pretrained == "nuclei":   
        diam_cells = 20 


    if args.shift:  
        finetuned_model = CellPoseLikelihoodCriteria(
        model= cellpose, kalman_filter=kalman_filter, cell_diam=diam_cells, lr=args.lr,
        total_iters=total_steps, batch_size=args.batch_size, weights_kalman_loss=tuple(args.w_kalman), 
        teflon_tracker=tracker_pmms_simulator, flow_loss=args.flow_loss, prob_loss=args.prob_loss)
    else : 
        finetuned_model = CellPoseLikelihoodCriteria(
        model= cellpose, kalman_filter=kalman_filter, cell_diam=diam_cells, lr=args.lr,
        total_iters=total_steps, batch_size=args.batch_size, weights_kalman_loss=tuple(args.w_kalman), 
        teflon_tracker=tracker_pmms, flow_loss=args.flow_loss, prob_loss=args.prob_loss)


    # --- 4. training ---
    # callback = SimpleCallback()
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
        "freeze_encoder": args.freeze_encoder,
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
