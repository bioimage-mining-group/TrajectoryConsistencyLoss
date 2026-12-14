"""
Etape 1 : pertes de consistance temporelle.
Portage de utils/losses.py du repo kreshuklab/learning-temporal-consistency.

Deux variantes, toutes deux entre frames consecutives d'un film :

  - DICE : gradient dans les DEUX frames (bidirectionnel)
  - BCE  : pred(t) detachee sert de pseudo-label pour pred(t+1)
           (unidirectionnel, plus stable)

Seule difference avec le repo : on prend des PROBABILITES (sigmoid applique
avant), pas des logits bruts — plus stable numeriquement.
"""

import torch
import torch.nn.functional as F
import lightning as pl
from torch.optim.lr_scheduler import  CosineAnnealingWarmRestarts
import lightning.pytorch as pl
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn.functional as F

import random
import numpy as np 

def _one_dice(p1, p2, smooth=1.0):
    """Soft Dice entre deux cartes de probabilites."""
    iflat = p1.reshape(-1)
    tflat = p2.reshape(-1)
    intersection = (iflat * tflat).sum()
    return 1.0 - ((2.0 * intersection + smooth) /
                  (iflat.sum() + tflat.sum() + smooth))


def temporal_loss_dice(preds, smooth=1.0):
    """Somme des Dice entre frames consecutives. Bidirectionnel."""
    loss = 0.0
    for i in range(len(preds) - 1):
        loss = loss + _one_dice(preds[i], preds[i + 1], smooth)
    return loss



class TemporalConsistencyModule(pl.LightningModule):
    def __init__(self, model, lr=1e-5, total_iter=None):
        """
        model      : InstanceTinyUnet pré-entraîné (déjà chargé du ckpt)
        loss       : "bce" ou "dice"
        lr         : learning rate du finetuning (petit : 1e-5, comme le
                     lr_time du repo)
        """
        super().__init__()
        self.model = model                  # Objet Cellpose complet
        self.net = model.net                # Réseau PyTorch
        self.lr = lr
        self.total_iters = total_iter

        
    def forward(self, x):
        return self.net(x)

    
    def _proba_fg(self, out):
        """Canal 0 -> probabilité fg."""
        return torch.sigmoid(out[:, 0:1])

    def training_step(self, batch, batch_idx):
        out_t = self.forward(batch["img_t"])[0]
        out_t1 = self.forward(batch["img_t1"])[0]

        # Extraction des logits cellprob
        logits_t = out_t[:, 2:3]
        logits_t1 = out_t1[:, 2:3]

        preds = [self._proba_fg(logits_t), self._proba_fg(logits_t1)]

        loss = temporal_loss_dice(preds)

        # diagnostics d'effondrement : moyenne des proba par frame.
        # Si les deux dérivent vers 0 ou 1, le modèle s'effondre.
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/mean_fg_t", preds[0].mean())
        self.log("train/mean_fg_t1", preds[1].mean())
        return loss


    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        n_cycles = 3
        T_0 = self.total_iters // n_cycles

        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=T_0,
            T_mult=1,
            eta_min=self.lr / 50
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step"
            }
        }




class TemporalPairDataset(Dataset):
    """Renvoie {"img_t": (C,H,W), "img_t1": (C,H,W)} : deux frames
    consecutives, memes augmentations geometriques, depuis des images
    prechargees en memoire."""

    def __init__(self, img_lists, transform=None, augment=True):
        """
        img_lists  : liste de sequences, chaque sequence = liste de frames
                     numpy (H,W) ou (C,H,W), DEJA normalisees (normalize_image)
        transform  : transforms.Compose([transforms.ToTensor()]) comme chez toi
        augment    : False pour la validation
        """
        self.seqs = [list(s) for s in img_lists]
        self.transform = transform
        self.augment = augment
        # index global : (seq_idx, frame_idx) pour chaque paire
        self.pairs = []
        for si, seq in enumerate(self.seqs):
            for fi in range(len(seq) - 1):
                self.pairs.append((si, fi))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        if self.augment:
            idx = np.random.randint(0, len(self))
        si, fi = self.pairs[idx]
        img1, img2 = self.seqs[si][fi], self.seqs[si][fi + 1]
        # print(f"Lecture paire : seq {si}, frames {fi} et {fi+1} → {img1.shape}, {img2.shape}")
        if self.augment:
            # geometrie PARTAGEE : une decision pour les deux frames
            if np.random.rand() < 0.5:
                img1, img2 = img1[:, ::-1], img2[:, ::-1]
            if np.random.rand() < 0.5:
                img1, img2 = img1[::-1], img2[::-1]
            k = np.random.randint(4)
            img1, img2 = np.rot90(img1, k), np.rot90(img2, k)
            img1, img2 = np.ascontiguousarray(img1), np.ascontiguousarray(img2)

        if self.transform is not None:
            img1, img2 = self.transform(img1), self.transform(img2)
        else:
            img1, img2 = torch.from_numpy(img1), torch.from_numpy(img2)

        if img1.ndim == 2:
            img1, img2 = img1.unsqueeze(0), img2.unsqueeze(0)
        img1= torch.cat(
                [img1, torch.zeros_like(img1)],
                dim=0)
        img2= torch.cat(
                [img2, torch.zeros_like(img2)],
                dim=0)
        return {"img_t": img1.float(), "img_t1": img2.float()}