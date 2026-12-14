
import torch
import torch.nn.functional as F
from skimage.segmentation import find_boundaries
from sklearn.cluster import DBSCAN
import torch.nn as nn



class SoftFlowCentroidExtractor(nn.Module):
    """
    Extraction différentiable de centroïdes à partir des flows Cellpose,
    indépendamment des masques d'instances.

    Entrées :
        flows     : (B, 2, H, W), canaux (dY, dX)
        cellprob  : (B, 1, H, W), logits avant sigmoid
        instances : optionnel, non utilisé

    Sortie :
        Liste de tenseurs (K_b, 2), coordonnées (y, x).
    """

    def __init__(
        self,
        niter=100,
        step=0.5,
        contour=True,
        cellprob_threshold=0.0,
        eps=2.0,
        min_samples=10,
        min_cluster_size=15,
    ):
        super().__init__()

        self.niter = niter
        self.step = step
        self.contour = contour

        self.cellprob_threshold = cellprob_threshold

        self.eps = eps
        self.min_samples = min_samples
        self.min_cluster_size = min_cluster_size

    def forward(self, flows, cellprob, instances=None):

        assert flows.dim() == 4 and flows.shape[1] == 2
        assert cellprob.dim() == 4 and cellprob.shape[1] == 1

        B, _, H, W = flows.shape
        device, dtype = flows.device, flows.dtype

        centroids_list = []

        for b in range(B):

            # -----------------------------------------
            # 1. Sélection des pixels du foreground
            # -----------------------------------------

            fg = (
                cellprob[b, 0].detach()
                > self.cellprob_threshold
            )

            if self.contour:

                fg_np = fg.cpu().numpy()

                fg_np = find_boundaries(
                    fg_np,
                    mode="inner"
                )

                fg = torch.from_numpy(fg_np).to(device)

            py, px = torch.where(fg)

            if px.numel() == 0:
                centroids_list.append(
                    flows.new_empty((0, 2))
                )
                continue

            pos = torch.stack(
                (px.to(dtype), py.to(dtype)),
                dim=0
            )  # (2, N), coordonnées (x, y)

            field = flows[b:b+1]

            # -----------------------------------------
            # 2. Intégration différentiable du flow
            # -----------------------------------------

            for _ in range(self.niter):

                gx = 2.0 * pos[0] / max(W - 1, 1) - 1.0
                gy = 2.0 * pos[1] / max(H - 1, 1) - 1.0

                grid = torch.stack(
                    (gx, gy), dim=-1
                ).reshape(1, 1, -1, 2)

                d = F.grid_sample(
                    field,
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True
                )

                d = d[0, :, 0, :].T  # (N, 2), (dy, dx)

                new_x = (
                    pos[0] + self.step * d[:, 1]
                ).clamp(0.0, W - 1)

                new_y = (
                    pos[1] + self.step * d[:, 0]
                ).clamp(0.0, H - 1)

                pos = torch.stack(
                    (new_x, new_y), dim=0
                )

            final_positions = pos.T  # (N, 2)

            # -----------------------------------------
            # 3. Clustering non différentiable
            # -----------------------------------------

            with torch.no_grad():

                labels = DBSCAN(
                    eps=self.eps,
                    min_samples=self.min_samples
                ).fit_predict(
                    final_positions.detach().float().cpu().numpy()
                )

                labels = torch.as_tensor(
                    labels,
                    device=device,
                    dtype=torch.long
                )

            # -----------------------------------------
            # 4. Extraction différentiable des centres
            # -----------------------------------------

            centroids = []

            for cluster_id in torch.unique(labels):

                # -1 correspond au bruit
                if cluster_id.item() == -1:
                    continue

                sel = labels == cluster_id

                if sel.sum().item() < self.min_cluster_size:
                    continue

                centroid = final_positions[sel].mean(dim=0)

                centroids.append(centroid)

            # -----------------------------------------
            # 5. Format de sortie (y, x)
            # -----------------------------------------

            if centroids:

                centroids = torch.stack(centroids, dim=0)

                centroids_list.append(
                    centroids[:, [1, 0]]
                )

            else:

                centroids_list.append(
                    flows.new_empty((0, 2))
                )

        return centroids_list


class SoftCentroidExtractor(nn.Module):
    def __init__(self, beta=100.0):
        """
        beta : contrôle la "softness" du centroïde
        - Pour des masques binaires : comportement identique à find_centeroid_coord
        - Pour des masques probabilistes : beta > 0 rend le centroïde plus concentré sur les pixels forts
        """
        super().__init__()
        self.beta = beta

    def forward(self, masks):  # (B, 1, H, W) ou (B, H, W)
        if masks.dim() == 4:
            masks = masks.squeeze(1)  # (B, H, W)
        
        B, H, W = masks.shape
        device = masks.device
        dtype = masks.dtype

        # Grilles X et Y
        y = torch.arange(H, device=device, dtype=dtype)
        x = torch.arange(W, device=device, dtype=dtype)
        x_grid, y_grid = torch.meshgrid(y, x, indexing='ij')  # (H, W)



        # Softmax pondérée si beta > 0, sinon simple normalisation
        masks_flat = masks.view(B, -1)

        if self.beta > 0:
            heatmaps_flat = F.softmax(masks_flat * self.beta, dim=1)
        else:
            heatmaps_flat = masks_flat / (masks_flat.sum(dim=1, keepdim=True) + 1e-8)

        heatmaps = heatmaps_flat.view(B, H, W)

        # Calcul des centroïdes
        cx = (x_grid * heatmaps).sum(dim=(1, 2))
        cy = (y_grid * heatmaps).sum(dim=(1, 2))

        return torch.stack([cx, cy], dim=1), heatmaps  # (B, 2)
