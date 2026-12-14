import numpy as np
from PIL import Image
from skimage.measure import regionprops
import nibabel as nib
from scipy.ndimage import center_of_mass
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.measure import regionprops
from pathlib import Path
import tifffile as tiff

def save_image(image, output_path):
    image_pil = Image.fromarray(image)
    image_pil.save(output_path)

    
def load_image(path):
    if path.suffix.lower() in (".tif", ".tiff"):
        img = tiff.imread(path)
    else:
        img = np.array(Image.open(path))

    if img.ndim == 3:
        img = img[..., 0]

    return img.astype(np.float32)


# def normalize_image(image, maxi=None):
#     image = image.astype(np.float64)  # Convertir en float64 dès le départ

#     if maxi is None:
#         maxi = np.amax(image)

#     mini = np.amin(image)
#     maxi_image = np.amax(image)

#     if mini == maxi_image:
#         return np.zeros_like(image, dtype=np.float64)  # Retourne un tableau de 0 si image est uniforme

#     image_norm = ((image - mini) / (maxi_image - mini)) * maxi
#     return image_norm

def percentile_normalize(img, low=1, high=99.8):
    p_low, p_high = np.percentile(img, (low, high))
    
    img_norm = (img - p_low) / (p_high - p_low)
    img_norm = np.clip(img_norm, 0, 1)
    
    return img_norm

def normalize_matrix(matrix, axis):
    return matrix / np.sum(matrix, axis=axis, keepdims=True)

def find_centroids_from_instance(instance_segmentation, return_area=False):
    labels = np.unique(instance_segmentation)
    labels = labels[labels != 0]
    centroids = np.array(
        center_of_mass(
            np.ones_like(instance_segmentation),
            labels=instance_segmentation,
            index=labels
        )
    )
    props = regionprops(instance_segmentation)
    if return_area:
        a = np.array([p.area for p in props], dtype=np.float32)
        return centroids, a
    return centroids

def construct_instance_from_distance_and_mask(distance_map, mask, threshold = 0.3):

    """
    Construit une segmentation d'instance à partir d'une carte de distance et d'un masque binaire.

    Paramètres :
    - distance_map : Carte de distance (2D numpy array)
    - mask : Masque binaire (2D numpy array)
    - threshold : Seuil pour la carte de distance pour déterminer les instances
    Retour :
    - instance_segmentation : Segmentation d'instance (2D numpy array)
    """
    # --- smoothing optionnel (recommandé) ---
    dist_smooth = ndi.gaussian_filter(distance_map, sigma=1)

    # --- détection des centres (seeds) ---
    coords = peak_local_max(
        dist_smooth,
        labels=mask,
        min_distance=10, threshold_abs = threshold
    )

    # --- création des markers ---
    markers = np.zeros_like(mask, dtype=np.int32)

    for k, (r, c) in enumerate(coords):
        markers[r, c] = k + 1

    # --- watershed ---
    instance_segmentation = watershed(
        -dist_smooth,
        markers,
        mask=mask
    )

    return instance_segmentation     

def make_run_dir(stage: str, base_dir: Path) -> Path:
    """Crée results/<stage>/<numéro>/ avec un numéro incrémental."""
    stage_dir = base_dir / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    existing = [int(p.name) for p in stage_dir.iterdir() if p.name.isdigit()]
    next_id = max(existing, default=0) + 1
    run_dir = stage_dir / f"{next_id:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def make_result_dir(model_dir: Path, *subdirs: str) -> Path:
    """Crée <model_dir>/<subdirs...>/ — rattache un résultat à un run existant.

    Ex: make_result_dir(model_dir, "predict", "02")
        → results/pretrain/001/predict/02/
    """
    result_dir = model_dir.joinpath(*subdirs)
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


