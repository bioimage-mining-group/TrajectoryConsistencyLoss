import numpy as np
from src.utils import save_image, normalize_image
from skimage.transform import resize
from glob import glob
from glob import glob
import argparse
import tifffile as tiff
from pathlib import Path
import imageio.v2 as imageio

IMG_SIZE = 512  # Taille des images après redimensionnement

# ---------------------------------------------------------------- ajouts
def normalize99(img, percentiles=(1.0, 99.0), clip=False):
    """Normalisation percentile par image, identique à cellpose.transforms.normalize99."""
    x = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(x, percentiles)
    if hi - lo <= 1e-3:                      # image plate -> pas de division par 0
        return np.zeros_like(x, dtype=np.float32)
    x = (x - lo) / (hi - lo)
    if clip:
        x = np.clip(x, 0.0, 1.0)
    return x


def rescale_by_diameter(image, scale, order):
    """Redimensionne d'un facteur scalaire (bilinéaire pour l'image, NN pour les masques)."""
    h, w = image.shape[:2]
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    out = resize(image, (new_h, new_w), order=order, preserve_range=True,
                 anti_aliasing=(order != 0))
    return out.astype(image.dtype)



def load_image_gray(path):
    img = imageio.imread(path)
    if img.ndim == 3:
        # RGB ou RGBA -> grayscale (pondération classique)
        img = img[..., :3] @ np.array([0.299, 0.587, 0.114])
    return img



def pad_to(image, target_size=(512, 512), pad_value=0):
    """Crop central si nécessaire, puis padding centré pour atteindre target_size."""
    target_h, target_w = target_size
    h, w = image.shape[:2]

    # Crop central si l'image est trop grande
    if h > target_h:
        top = (h - target_h) // 2
        image = image[top:top + target_h, :]
        print(f"[warn] image {w}x{h} > {target_w}x{target_h} après rescale -> crop central")

    if w > target_w:
        left = (w - target_w) // 2
        image = image[:, left:left + target_w]
        print(f"[warn] image {w}x{h} > {target_w}x{target_h} après rescale -> crop central")

    # Padding centré si l'image est trop petite
    h, w = image.shape[:2]
    pad_h, pad_w = target_h - h, target_w - w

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


def preprocess_seq(seq_dir: Path, output_dir: Path,
                   known_diameter=30.0, target_diameter=30.0, do_rescale=True):
    """known_diameter = diamètre moyen connu de ton dataset (en px, résolution native).
    Toutes les images sont redimensionnées du MÊME facteur
    scale = target_diameter / known_diameter.
    """
    scale = target_diameter / float(known_diameter) if do_rescale else 1.0
    print(f">>> diamètre moyen connu = {known_diameter:.2f} px "
          f"-> scale = {scale:.4f} (cible {target_diameter:.1f} px)")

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

            print(f"Processing image {i+1}/{len(image_files)}")
            gt_image = imageio.imread(gt_f)
            if do_rescale:
                gt_image = rescale_by_diameter(gt_image, scale, order=0)   # NN obligatoire
            gt_image = pad_to(gt_image, target_size, pad_value=0)
            gt_list.append(gt_image)
            save_image(gt_image, output_dir / "gt_instances"/ f"gt_time_{i:03d}.tif")

            image = load_image_gray(img_f)
            image = normalize99(image, percentiles=(1.0, 99.0))   # AVANT le resize
            if do_rescale:
                image = rescale_by_diameter(image, scale, order=1)
            image = pad_to(image, target_size, pad_value=0)
            img_list.append(image)
            save_image(image, output_dir / "images"/ f"image_time_{i:03d}.tif")

        tiff.imwrite(output_dir / "gt_instances" / "label_tot.tif", np.stack(gt_list), imagej=True)
        tiff.imwrite(output_dir / "images" / "image_tot.tif", np.stack(img_list).astype(np.float32),imagej=True)
    else :
        for i, (img_f) in enumerate(image_files):

            print(f"Processing image {i+1}/{len(image_files)}")
            image = load_image_gray(img_f)
            image = normalize99(image, percentiles=(1.0, 99.0))   # AVANT le resize
            if do_rescale:
                image = rescale_by_diameter(image, scale, order=1)
            image = pad_to(image, target_size, pad_value=0)
            img_list.append(image)
            save_image(image, output_dir / "images"/ f"image_time_{i:03d}.tif")

        tiff.imwrite(output_dir / "images" / "image_tot.tif", np.stack(img_list).astype(np.float32),imagej=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prétraite une séquence d'images")
    parser.add_argument("--seq-dir", required=True, type=Path,
                        help="Dossier de la séquence (ex: data/GOWT1/02)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Dossier de sortie (défaut: <seq-dir>/cellpose_preprocessed_{target_diameter})")
    parser.add_argument("--known-diameter", type=float, required=True,
                        help="Diamètre moyen connu du dataset, en px à la résolution native")
    parser.add_argument("--target-diameter", type=float, default=17.0,
                        help="Diamètre visé après rescale (17.0 px par défaut, comme Cellpose)")
    args = parser.parse_args()

    out_dir = args.out_dir or (args.seq_dir / f"cellpose_preprocessed_{args.target_diameter}")
    preprocess_seq(args.seq_dir, out_dir,
                   known_diameter=args.known_diameter,
                   target_diameter=args.target_diameter)
    