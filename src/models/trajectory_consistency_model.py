
from src.utils import *
import lightning as L
import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
from src.nn_utils.kalman_loss import WeightedKalmanLikelihoodLossBatched
from torch.nn.utils.rnn import pad_sequence
import matplotlib.pyplot as plt
import numpy as np

from src.models.centroid_extractors import SoftFlowSpecialCentroidExtractor, SoftCentroidExtractor
    

class CellPoseLikelihoodCriteria(L.LightningModule):
    def __init__(self, model, kalman_filter=None, cell_diam=5, lr=1e-3, total_iters=25, batch_size=32, weights_kalman_loss=(1.0, 1.0, 0.0), teflon_tracker = None, flow_loss = True, prob_loss = True):  
        super(CellPoseLikelihoodCriteria, self).__init__()

        self.model = model                  # Objet Cellpose complet
        self.net = model.net                # Réseau PyTorch
        self.extractor = SoftFlowSpecialCentroidExtractor(niter=cell_diam, step=0.5)

        self.prob_extractor = SoftCentroidExtractor(beta=100.0)

        self.kalman_filter = kalman_filter
        self.loss_function = WeightedKalmanLikelihoodLossBatched(self.kalman_filter, weights_kalman_loss)
        self.flow_loss = flow_loss
        self.prob_loss = prob_loss

        self.lr = lr
        self.total_iters = total_iters
        self.batch_size = batch_size  


        self.last_x = []
        self.last_p = []

        self.restart = True
        self.prev_seq = None

        self.cells_follow_up = []

        self.last_x = None
        self.last_p = None
        self.teflon_tracker = teflon_tracker
        self.likelihood = []




    def forward(self, x):

        return self.net(x)


    def extract_observations_cellprob(self, z, instances):
        """
        z : (B*n, 3, H, W)
        instances : (B*n, H, W), labels des instances

        Retour :
            Liste de B*n tenseurs (Ni, 3)
            Observations : [x, y, aire]
        """

        cellprob = z[:, 2]  # (B*n, H, W)
        cellprob_sigmoid = torch.sigmoid(cellprob)

        observations_batch = []
        extractor = SoftCentroidExtractor(beta=100)

        for i in range(instances.shape[0]):

            N = int(instances[i].max().item())

            if N == 0:
                observations_batch.append(z.new_empty((0, 3)))
                continue

            # Masques binaires des instances
            instance_masks = (
                instances[i][None] ==
                torch.arange(
                    1, N + 1,
                    device=instances.device
                )[:, None, None]
            )  # (N, H, W)

            # Pondération par cellprob
            instance_heatmaps = (
                cellprob_sigmoid[i][None, :, :] * instance_masks.float()
            )  # (N, H, W)

            # Extraction des centroïdes différentiables
            centroids, _ = extractor(instance_heatmaps)  # (N, 2)

            # Aires différentiables
            areas = instance_heatmaps.sum(dim=(-2, -1))  # (N,)

            # Observations : [x, y, aire]
            observations = torch.cat(
                [centroids, areas.unsqueeze(-1)],
                dim=-1
            )  # (N, 3)

            observations_batch.append(observations)
        # self.plot_cellpose_observations(
        # z,
        # instances,
        # observations_batch,
        # frame_idx=0
        # )
        return observations_batch


    def extract_observations(self, z, instances):
        """
        z : (B*n, 3, H, W)
        Retourne une liste de tenseurs (K_i, 3)
        contenant les observations (y, x, area).
        """

        flows = z[:, 0:2]
        cellprob = z[:, 2:3]

        observations_batch = []

        for i in range(z.shape[0]):

            centroids = self.extractor(
                flows[i:i+1],
                cellprob[i:i+1],
                instances[i:i+1]
            )[0]

            # Aire constante pour chaque centroïde détecté
            areas = centroids.new_full(
                (centroids.shape[0], 1),
                1.0
            )

            observations = torch.cat(
                [centroids, areas],
                dim=-1
            )

            observations_batch.append(observations)

        return observations_batch

    def associate_trajectories(self,observations):
        """
        centroids : B*n, 3 :listes de centroides avec l'aire [x, y, A] de une sequence de taille n
        return : B*n, 2 : B séquences de n images avec 2 coordonnées associées
        """
        # retour sur cpu pour utiliser teflon 
        centroids_numpy = []
        for obs in observations:
            coordinates = obs[:, :2]
            centroids_numpy.append(coordinates.detach().float().cpu().numpy())
        napari_tracks_pmms = self.teflon_tracker.track(
            observations=centroids_numpy,
            output_in_napari_format=True,
            forward_backward=True,
        )
        tracks_to_convert = []
        tracks_to_convert_numpy = []

        track = [napari_tracks_pmms[0]]
        for i in range(1, napari_tracks_pmms.shape[0]):
            if napari_tracks_pmms[i, 0] == napari_tracks_pmms[i-1, 0]:
                track.append(napari_tracks_pmms[i])
            else:
                tracks_to_convert.append(torch.from_numpy(np.array(track)).to(self.device, dtype=observations[0].dtype))
                tracks_to_convert_numpy.append(np.array(track))
                track = [napari_tracks_pmms[i]]
        tracks_to_convert.append(torch.from_numpy(np.array(track)).to(self.device, dtype=observations[0].dtype))
        tracks_to_convert_numpy.append(np.array(track))

        return tracks_to_convert, tracks_to_convert_numpy

    def associate_differentiable_observations(self, observations, tracks):
        tracks_differentiables = []
        for track in tracks:
            obs_track = []

            for i in range(track.shape[0]):
                f = int(track[i, 1])
                xy = track[i, 2:4]
                obs_frame = observations[f]  # (Nf, 2)
                dist = torch.cdist(xy[None], obs_frame[:, :2][None])[0]
                idx = dist.argmin()
                obs_track.append(obs_frame[idx])

            tracks_differentiables.append(torch.stack(obs_track))
        return tracks_differentiables

    def compute_trajectory_loss(self, obs_flow, reverse=False):
        # 1. Association des observations aux trajectoires
        segmentations_tracks, _ = self.associate_trajectories(obs_flow)
        tracks_diff = self.associate_differentiable_observations( obs_flow, segmentations_tracks )

        # 2. Padding des trajectoires
        lengths = torch.tensor([t.size(0) for t in tracks_diff], device=self.device)
        T_max = lengths.max().item()
        tracks = pad_sequence(tracks_diff, batch_first=True)

        # Masque des observations valides
        valid_track_mask = (torch.arange(T_max, device=self.device).unsqueeze(0) < lengths.unsqueeze(1))
        
        # 4. Passage Kalman forward
        x_pred_all, p_pred_all, x_all, p_all, lik_all, loss_mask = (self._run_kalman_pass(tracks, lengths, valid_track_mask, reverse=reverse))

        # 5. Calcul de la loss
        batch_loss, per_point_loss, full_ll = self.loss_function(tracks, x_pred_all, p_pred_all, loss_mask)

        step_loss = batch_loss.sum()
        n_loss_terms = loss_mask.sum()

        return {
            "loss": step_loss,
            "n_loss_terms": n_loss_terms,
            "tracks": tracks,
            "lengths": lengths,
            "valid_track_mask": valid_track_mask,
            "loss_mask": loss_mask,
            "batch_loss": batch_loss,
            "per_point_loss": per_point_loss,
            "full_ll": full_ll,
            "x_pred_all": x_pred_all,
            "p_pred_all": p_pred_all,
            "x_all": x_all,
            "p_all": p_all,
            "lik_all": lik_all,
            "segmentations_tracks": segmentations_tracks,
        }
    
    
    def _run_kalman_pass(self, tracks, lengths, valid_track_mask, reverse=False):
        """
        Fait un passage du filtre de Kalman sur les trajectoires.
        reverse=False : t = 0 .. T_max-1 (sens du temps)
        reverse=True  : t = T_max-1 .. 0 (temps inversé)
        Retourne (x_pred_all, p_pred_all, x_all, p_all, lik_all, loss_mask) alignés
        sur l'axe temporel ORIGINAL de tracks.
        """
        N, T_max, _ = tracks.shape
        coord_dim = self.kalman_filter.n

        x_pred_all = torch.zeros((N, T_max, coord_dim), dtype=self.dtype, device=self.device)
        p_pred_all = torch.zeros((N, T_max, coord_dim, coord_dim), dtype=self.dtype, device=self.device)
        x_all      = torch.zeros((N, T_max, coord_dim), dtype=self.dtype, device=self.device)
        p_all      = torch.zeros((N, T_max, coord_dim, coord_dim), dtype=self.dtype, device=self.device)
        lik_all    = torch.zeros((N, T_max), dtype=self.dtype, device=self.device)
        loss_mask  = torch.zeros((N, T_max), dtype=torch.bool, device=self.device)

        restart = torch.ones(N, dtype=torch.bool, device=self.device)
        last_x = torch.zeros((N, coord_dim), dtype=self.dtype, device=self.device)
        last_p = torch.zeros((N, coord_dim, coord_dim), dtype=self.dtype, device=self.device)
        k_all = torch.zeros((N, T_max, coord_dim, 3), dtype=self.dtype, device=self.device)

        time_order = range(T_max - 1, -1, -1) if reverse else range(T_max)

        with torch.no_grad():
            for t in time_order:
                active = valid_track_mask[:, t]
                if not active.any():
                    continue   # NB: en backward on ne peut pas `break` au premier t vide,
                            # les trajectoires courtes deviennent actives plus tard

                obs_t = tracks[:, t]

                # Cas 1 : Restart / Init
                need_init = active & restart
                if need_init.any():
                    x_init, p_init = self.kalman_filter.initialisation(
                        tracks=tracks, t=t, lengths=lengths, mask=need_init, reverse=reverse)

                    last_x[need_init] = x_init[need_init]
                    last_p[need_init] = p_init[need_init]
                    x_pred_all[need_init, t] = x_init[need_init]
                    p_pred_all[need_init, t] = p_init[need_init]
                    x_all[need_init, t] = x_init[need_init]
                    p_all[need_init, t] = p_init[need_init]
                    lik_all[need_init, t] = 1.0
                    k_all[need_init, t] = 0.0
                    restart[need_init] = False
                    loss_mask[need_init, t] = False

                # Cas 2 : Step classique
                need_step = active & ~need_init
                if need_step.any():
                    x_pred, p_pred = self.kalman_filter.predict_batched(last_x, last_p)
                    x_pred_all[need_step, t] = x_pred[need_step]
                    p_pred_all[need_step, t] = p_pred[need_step]

                    _, lik_comp = self.kalman_filter.detailed_estimated_likelihood(obs_t, x_pred, p_pred)
                    weighted_lik = (lik_comp * self.loss_function.weights).sum(dim=-1)
                    lik_all[need_step, t] = torch.exp(weighted_lik[need_step])

                    x_u, p_u, k_u = self.kalman_filter.update_batched(x_pred, p_pred, obs_t)


                    last_x[need_step] = x_u[need_step]
                    last_p[need_step] = p_u[need_step]
                    x_all[need_step, t] = x_u[need_step]
                    p_all[need_step, t] = p_u[need_step]
                    k_all[need_step, t] = k_u[need_step]
                    loss_mask[need_step, t] = True


        return x_pred_all, p_pred_all, x_all, p_all, lik_all, loss_mask

    
    def training_step(self, batch, batch_idx):

        self.train()
        images, __ = batch      
        # images = images.float() 
        B, m, n, C, H, W = images.shape
        total_loss = 0.0
        number_of_point = 0
        save_visualization = batch_idx == 0
        if save_visualization:
            self.visualization_data = []
        for j in range(m):
            if j == 0 and batch_idx == 0:
                self.cells_follow_up = []

            seq = images[:,j]
            seq = seq.reshape(B*n, C, H, W)

            with torch.no_grad():
                imgs = [b for b in seq.detach().cpu().numpy()]   # liste de (2, 512, 512)
                instances, flows, styles = self.model.eval(imgs, channels = [0,0], channel_axis = 0, invert=False, normalize=False, rescale = 1.0)

            seq = torch.cat(
                [seq, torch.zeros_like(seq)],
                dim=1,
            )
            outputs = self.net(seq)
            instances = torch.as_tensor(instances, dtype=torch.long, device=outputs[0].device)

            # etape extraction des centroids differentiables et de ces trajectoires
            if self.flow_loss:
                obs_flow = self.extract_observations(outputs[0], instances) 
                result_flow = self.compute_trajectory_loss(obs_flow, reverse=False)
                total_loss += result_flow["loss"]
                number_of_point += result_flow["n_loss_terms"]

                result_flow = self.compute_trajectory_loss(obs_flow, reverse=True)
                total_loss += result_flow["loss"]
                number_of_point += result_flow["n_loss_terms"]


            # etape extraction des centroids differentiables et de ces trajectoires
            if self.prob_loss:
                obs_prob = self.extract_observations_cellprob(outputs[0], instances) 
                result_prob = self.compute_trajectory_loss(obs_prob, reverse=False)
                total_loss += result_prob["loss"]
                number_of_point += result_prob["n_loss_terms"]

                result_prob = self.compute_trajectory_loss(obs_prob, reverse=True)
                total_loss += result_prob["loss"]
                number_of_point += result_prob["n_loss_terms"]

        if save_visualization:
            if self.flow_loss:
                if batch_idx == 0:
                    self.visualization_data.append({

                        # Images et sorties Cellpose
                        "images": images[:, j].detach().cpu(),
                        "instances": [
                            mask.detach().cpu()
                            for mask in instances
                        ],
                        "flows": outputs[0][:, :2].detach().cpu(),
                        "cellprob": outputs[0][:, 2].detach().cpu(),

                        # Centroïdes avant association
                        "observations": [
                            obs.detach().cpu()
                            for obs in obs_flow
                        ],

                        # Trajectoires associées avec leurs indices temporels
                        "segmentations_tracks": [
                            track.detach().cpu()
                            for track in result_flow["segmentations_tracks"]
                        ],

                        # Observations différentiables après association
                        "tracks": result_flow["tracks"].detach().cpu(),
                        "lengths": result_flow["lengths"].detach().cpu(),

                        # Résultats Kalman
                        "x_pred": result_flow["x_pred_all"].detach().cpu(),
                        "x_est": result_flow["x_all"].detach().cpu(),

                        # Loss
                        "per_point_loss": result_flow["per_point_loss"].detach().cpu(),
                    })
            else :
                if batch_idx == 0:
                    self.visualization_data.append({

                        # Images et sorties Cellpose
                        "images": images[:, j].detach().cpu(),
                        "instances": [
                            mask.detach().cpu()
                            for mask in instances
                        ],
                        "flows": outputs[0][:, :2].detach().cpu(),
                        "cellprob": outputs[0][:, 2].detach().cpu(),

                        # Centroïdes avant association
                        "observations": [
                            obs.detach().cpu()
                            for obs in obs_prob
                        ],

                        # Trajectoires associées avec leurs indices temporels
                        "segmentations_tracks": [
                            track.detach().cpu()
                            for track in result_prob["segmentations_tracks"]
                        ],

                        # Observations différentiables après association
                        "tracks": result_prob["tracks"].detach().cpu(),
                        "lengths": result_prob["lengths"].detach().cpu(),

                        # Résultats Kalman
                        "x_pred": result_prob["x_pred_all"].detach().cpu(),
                        "x_est": result_prob["x_all"].detach().cpu(),

                        # Loss
                        "per_point_loss": result_prob["per_point_loss"].detach().cpu(),
                    })

         
            
        total_loss /= max(1, number_of_point)
        self.log("train_loss", total_loss)

        return {
        "loss": total_loss,
        "tracks":self.cells_follow_up if batch_idx == 0 else None,
        }


    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        n_cycles = 3
        T_0 = max(1, self.total_iters // n_cycles)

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

