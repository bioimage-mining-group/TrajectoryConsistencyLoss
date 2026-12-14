import lightning.pytorch as pl
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn.functional as F

import random
import numpy as np 
# from torchvision.transforms import functional as TF


def dihedral_transform(img, labels):
    """Applique une rotation de k*90° + flip horizontal aléatoire,
    identique sur l'image et les labels. Aucune interpolation.
    img    : (H, W) ou (C, H, W)
    labels : (H, W), int
    """
    k = random.randint(0, 3)
    flip = random.random() < 0.5

    # flip horizontal d'abord (axes d'espace)
    if flip:
        img = np.flip(img, axis=-1).copy()
        labels = np.flip(labels, axis=-1).copy()

    # rotation de k*90°
    if k > 0:
        img = np.rot90(img, k, axes=(-2, -1)).copy()
        labels = np.rot90(labels, k, axes=(-2, -1)).copy()

    return img, labels


class InstanceCellsDatasetArray(Dataset):
    def __init__(self, list_img, list_gt, transform=None, target_transform=None, augment=True):
        self.imgs = list_img.copy()
        self.transform = transform
        self.target_transform = target_transform
        self.augment = augment

        self.gts_training = list_gt.copy()

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = self.imgs[idx]
        gts = self.gts_training[idx]

        if self.augment:    
            img, gts = dihedral_transform(img, gts)

        # --- image ---
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = torch.tensor(img, dtype=torch.float32)


        # img = pad_to_multiple(img, multiple=16)
    
        if self.target_transform is not None:
            gts = self.target_transform(gts)

        gts = torch.tensor(gts, dtype=torch.float32)

        return img, gts

def pad_to_multiple(x, multiple=16):
    shape = x.shape

    pad_h = (multiple - shape[-2] % multiple) % multiple
    pad_w = (multiple - shape[-1] % multiple) % multiple

    return F.pad(x, (0, pad_w, 0, pad_h))


class FixedBlockDataset(Dataset):
    """
    img_lists: liste de listes d'images. Chaque liste correspond à une séquence temporelle (m séquences de n images)
    sequence_length: nombre d'images consécutives par bloc temporel
    stride: pas entre le début de deux blocs. Par défaut = sequence_length (blocs disjoints).
            Pour un recouvrement de `overlap` frames : stride = sequence_length - overlap.
    """
    def __init__(self, img_lists, gt_lists, sequence_length, stride=None,
                 transform=None, target_transform=None):
        self.img_lists = img_lists
        self.gt_lists = gt_lists
        self.sequence_length = sequence_length
        self.stride = stride if stride is not None else sequence_length
        assert self.stride > 0, "stride doit être >= 1"
        self.transform = transform
        self.target_transform = target_transform

        # nombre de blocs couvrant toute la séquence (avec le dernier bloc qui peut dépasser -> clampé)
        n = min(len(seq) for seq in img_lists)
        self.num_blocks = 1 + (n - self.sequence_length) // self.stride

    def __len__(self):
        return self.num_blocks

    def __getitem__(self, idx):
        start = idx * self.stride
        end = start + self.sequence_length

        batch_imgs, batch_labels = [], []
        for seq_imgs, seq_labels in zip(self.img_lists, self.gt_lists):
            imgs = seq_imgs[start:end]
            labels = seq_labels[start:end]

            if self.transform:
                imgs = [self.transform(im) for im in imgs]
            if self.target_transform:
                labels = [self.target_transform(l) for l in labels]

            batch_imgs.append(torch.stack(imgs))
            batch_labels.append(torch.stack(labels))

        return torch.stack(batch_imgs), torch.stack(batch_labels)

    

class FixedBlockDataModule(pl.LightningDataModule):

    def __init__(self, train_set, val_set=None, batch_size=4, num_workers=0):
        super().__init__()
        self.train_set = train_set
        self.val_set = val_set
        self.batch_size = batch_size
        self.num_workers = num_workers

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=False,   # blocs temporels déjà structurés
            num_workers=self.num_workers,
            drop_last=False,
        )

    def val_dataloader(self):
        if self.val_set is None:
            return None
        
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
        )
