import numpy as np
from src.utils import *
from glob import glob
import argparse
import tifffile as tiff
from pathlib import Path
import imageio.v2 as imageio

from config import DATASETS, CELL_DIAMETERS, TARGET_DIAMETER

IMG_SIZE = 512



def pad_to(image, target_size=(512, 512), pad_value=0):
    """Crop central si nécessaire, puis padding centré."""
    target_h, target_w = target_size
    h, w = image.shape[:2]

    if h > target_h:
        top = (h - target_h) // 2
        image = image[top:top + target_h, :]
        print(
            f"[warn] image {w}x{h} > "
            f"{target_w}x{target_h} après rescale -> crop central"
        )

    if w > target_w:
        left = (w - target_w) // 2
        image = image[:, left:left + target_w]
        print(
            f"[warn] image {w}x{h} > "
            f"{target_w}x{target_h} après rescale -> crop central"
        )

    h, w = image.shape[:2]

    pad_h = target_h - h
    pad_w = target_w - w

    pad_top = pad_h // 2
    pad_left = pad_w // 2

    return np.pad(
        image,
        (
            (pad_top, pad_h - pad_top),
            (pad_left, pad_w - pad_left)
        ),
        mode="constant",
        constant_values=pad_value
    )


def preprocess_seq(
    seq_dir: Path,
    output_dir: Path,
    known_diameter=30.0,
    target_diameter=30.0,
    do_rescale=True
):
    """Redimensionnement des images selon le diamètre moyen du dataset."""

    scale = target_diameter / float(known_diameter) if do_rescale else 1.0

    print(
        f">>> diamètre moyen connu = {known_diameter:.2f} px "
        f"-> scale = {scale:.4f} (cible {target_diameter:.1f} px)"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    for subdir in ["images", "gt_instances"]:
        (output_dir / subdir).mkdir(exist_ok=True)

    image_files = sorted(glob(f"{seq_dir}/*.tif"))
    print(image_files)

    gt_files = sorted(glob(f"{seq_dir}_ST/SEG/*.tif"))
    has_gt = len(gt_files) > 0

    img_list = []
    gt_list = []

    target_size = (IMG_SIZE, IMG_SIZE)

    if has_gt:

        for i, (img_f, gt_f) in enumerate(zip(image_files, gt_files)):

            print(f"Processing image {i + 1}/{len(image_files)}")

            # Ground truth
            gt_image = imageio.imread(gt_f)

            if do_rescale:
                gt_image = rescale_by_diameter(gt_image, scale, order=0)

            gt_image = pad_to(gt_image, target_size, pad_value=0)

            gt_list.append(gt_image)

            save_image(
                gt_image,
                output_dir / "gt_instances" / f"gt_time_{i:03d}.tif"
            )

            # Image
            image = load_image_gray(img_f)
            image = normalize99(image, percentiles=(1.0, 99.0))

            if do_rescale:
                image = rescale_by_diameter(image, scale, order=1)

            image = pad_to(image, target_size, pad_value=0)

            img_list.append(image)

            save_image(
                image,
                output_dir / "images" / f"image_time_{i:03d}.tif"
            )

        tiff.imwrite(
            output_dir / "gt_instances" / "label_tot.tif",
            np.stack(gt_list),
            imagej=True
        )

        tiff.imwrite(
            output_dir / "images" / "image_tot.tif",
            np.stack(img_list).astype(np.float32),
            imagej=True
        )

    else:

        for i, img_f in enumerate(image_files):

            print(f"Processing image {i + 1}/{len(image_files)}")

            image = load_image_gray(img_f)
            image = normalize99(image, percentiles=(1.0, 99.0))

            if do_rescale:
                image = rescale_by_diameter(image, scale, order=1)

            image = pad_to(image, target_size, pad_value=0)

            img_list.append(image)

            save_image(
                image,
                output_dir / "images" / f"image_time_{i:03d}.tif"
            )

        tiff.imwrite(
            output_dir / "images" / "image_tot.tif",
            np.stack(img_list).astype(np.float32),
            imagej=True
        )


# ============================================================
# Command-line interface
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Preprocess image sequences for Cellpose."
    )

    parser.add_argument(
        "--dataset",
        default="GOWT1",
        choices=list(DATASETS.keys()),
        help="Dataset to preprocess."
    )

    parser.add_argument(
        "--seq",
        nargs="+",
        default=["01", "02"],
        help="Sequences to preprocess."
    )

    parser.add_argument(
        "--pretrained",
        default="nuclei",
        choices=list(TARGET_DIAMETER.keys()),
        help="Pretrained Cellpose model."
    )

    args = parser.parse_args()

    if args.dataset not in CELL_DIAMETERS:
        parser.error(f"No cell diameter defined for {args.dataset}.")

    known_diameter = CELL_DIAMETERS[args.dataset]
    target_diameter = float(TARGET_DIAMETER[args.pretrained])

    for seq in args.seq:

        if seq not in DATASETS[args.dataset]:
            parser.error(
                f"Sequence {seq} is not available for {args.dataset}."
            )

        seq_dir = DATASETS[args.dataset][seq]

        out_dir = (
            seq_dir / f"cellpose_preprocessed_{target_diameter}"
        )

        print(f"\nDataset: {args.dataset}")
        print(f"Sequence: {seq}")
        print(f"Pretrained model: {args.pretrained}")
        print(f"Output directory: {out_dir}")

        preprocess_seq(
            seq_dir,
            out_dir,
            known_diameter=known_diameter,
            target_diameter=target_diameter
        )