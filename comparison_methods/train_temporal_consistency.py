import argparse
import json
from pathlib import Path
import torch

import lightning as pl
from torch.utils.data import DataLoader
from lightning.pytorch.loggers import TensorBoardLogger
import numpy as np

from config import DATASETS, RESULTS_DIR
from config import SPLIT_RATIO_FINETUNE as SPLIT_RATIO
from src.utils import make_run_dir
from comparison_methods.temporal_consistency_model import TemporalConsistencyModule
from pathlib import Path

from comparison_methods.temporal_consistency_model import TemporalPairDataset
from src.utils import read_image
from cellpose import models

def get_parser():
    parser = argparse.ArgumentParser(description="temporal consistency fine-tuning")

    parser.add_argument("--dataset", default="GOWT1", choices=list(DATASETS.keys()))
    parser.add_argument("--seq", nargs="+", default=["02"],
                        choices=["01", "02", "03", "04", "05"])
    parser.add_argument("--pretrained", type=str,default="nuclei", choices=["cyto3", "nuclei"],
                        help="model de cellpose pré-entraîné (ex: cyto3, nuclei)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shift", action="store_true")

    return parser


def main():
    args = get_parser().parse_args()

    pl.seed_everything(args.seed, workers=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    run_dir = make_run_dir(
        f"{args.dataset}/cellpose_temporal_consistency", RESULTS_DIR
    )
    if args.pretrained == "cyto3":
        diam_cells = "30.0"
    elif args.pretrained == "nuclei":
        diam_cells = "17.0"
    run_dir.mkdir(parents=True, exist_ok=True)
    # 1. Préparer le dataset
    seq = args.seq[0]  # pour l'instant, on ne gère qu'une seule séquence
    seq_dir = Path(DATASETS[args.dataset][seq])
    image_files = sorted((seq_dir / f"cellpose_preprocessed_{diam_cells}/images").glob("image_time_*.tif"))
   
    if args.shift:
        image_files = sorted((seq_dir / f"cellpose_preprocessed_{diam_cells}_shift" / "images").glob("image_time_*.tif"))[:61]

    img_list, gt_list = [], []
    for i, f in enumerate(image_files):
        img = read_image(f)
        img_list.append(img)     # [H, W]
        gt_list.append(np.zeros_like(img))   # [2, H, W] (fg + dist)



    train_ds = TemporalPairDataset([img_list], augment=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    total_steps = len(train_ds) * args.max_epochs


    cellpose = models.CellposeModel(
            gpu=torch.cuda.is_available(),
            pretrained_model=args.pretrained,
        )
    


    #4 Initialiser temporal consistency module
    temporal_module = TemporalConsistencyModule(
        model=cellpose,
        lr=args.lr,
        total_iter=total_steps,
    )

    # 5. Entraîner
    logger = TensorBoardLogger(
        save_dir=str(run_dir),
        name="",
        version="",
    )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        logger=logger,
        log_every_n_steps=1,
        callbacks=[],
        deterministic=True,
        precision="bf16-mixed",

    )

    trainer.fit(temporal_module, train_dataloaders=train_dl)

    # 6. Sauvegarder
    trainer.save_checkpoint(run_dir / "final_model_weights.ckpt")



    config = {
            "dataset": args.dataset, "sequence": "05",
            "is_train_seq": True,  "batch_size": args.batch_size,
            "path_pretrained_model": str(args.pretrained),
            "lr": args.lr, 
            "max_epochs": args.max_epochs,
            "seed": args.seed,
        }
        
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"run → {run_dir}")

if __name__ == "__main__":
    main() 
