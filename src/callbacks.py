
from src.utils import *
import lightning as L
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import os 
import torch 
from dataclasses import dataclass


from pathlib import Path
import torch
from lightning.pytorch.callbacks import Callback

@dataclass
class TrackHistory:
    observations: torch.Tensor      # (T,2)
    predictions: torch.Tensor       # (T,4)
    updates: torch.Tensor           # (T,4)
    likelihood: torch.Tensor        # (T,)
    # teflon_track: np.ndarray        # (T,4)
    batch_idx: int
    loss: float


@dataclass
class SequenceHistory:
    sequence_id: int
    tracks: list[TrackHistory]


def load_gt(df, image_size):

    gt_tracks = []

    H, W = image_size

    for cell_id in df["cellule_id"].unique():

        cell = df[df["cellule_id"] == cell_id]

        coords = np.stack(cell["coordonnees"].values)

        # enlever les positions hors image
        mask = (
            (coords[:,0] >= 0) &
            (coords[:,0] < W) &
            (coords[:,1] >= 0) &
            (coords[:,1] < H)
        )

        coords = coords[mask]

        gt_tracks.append(torch.tensor(
            coords,
            dtype=torch.float32
        )) 

    return gt_tracks


class RealMulticellCallback(L.Callback):
    def __init__(self, gt = None):
        super().__init__()
        # historique de toutes les époques
        self.epoch_tracks = []
        self.colors = {
            "obs": "blue",
            "pred": "red",
            "update": "green"
        }
        self.batch_losses = []
        self.epoch_batch_losses = []
        if gt is not None :
            self.gt = load_gt(gt, (512, 512) )
        else:
            self.gt = None
        
        self.restart_threshold = []


    def on_train_epoch_start(self, trainer, pl_module):
        self.current_tracks = []   
        self.batch_losses = []
     
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx == 0:      # on ne suit que la première séquence
            self.current_tracks = outputs["tracks"]
        self.batch_losses.append(outputs["loss"].item())


    def on_train_epoch_end(self, trainer, pl_module):
        self.restart_threshold.append(pl_module.restart_threshold)
        self.epoch_tracks.append(self.current_tracks)
        self.epoch_batch_losses.append(self.batch_losses.copy())

        # Génération des figures
        traj_fig = self.generate_trajectory_figure()
        loss_fig, prob_fig = self.generate_loss_figure()
        threshold_fig = self.generate_threshold_figure()


        # HTML complet
        total_html = f"""
        <html>
            <body style="display:flex; flex-direction:column; gap:40px;">
                <h2>Trajectoires</h2>
                {pio.to_html(traj_fig, include_plotlyjs='cdn', full_html=False)}

                <h2>Fonction de coût</h2>
                {pio.to_html(loss_fig, include_plotlyjs=False, full_html=False)}

                <h2>treshold</h2>
                {pio.to_html(threshold_fig, include_plotlyjs=False, full_html=False)}
            </body>
        </html>
        """
                # <h2>Likelihood</h2>
                # {pio.to_html(prob_fig, include_plotlyjs=False, full_html=False)}
                
        html_path = os.path.join(
            pl_module.logger.log_dir,
            "training_figures.html",
        )

        with open(html_path, "w") as f:
            f.write(total_html)
        
        html_path = os.path.join("html_visualizations","training_figures.html",)

        with open(html_path, "w") as f:
            f.write(total_html)
    
    def generate_trajectory_figure(self):

        fig = go.Figure()
        steps = []
        trace_per_epoch = []

        # ===== GT (une seule fois) =====
        if self.gt is not None:
            n_gt_traces = len(self.gt)
            for track_id, gt in enumerate(self.gt):
                gt = gt.numpy()
                fig.add_trace(
                    go.Scatter(
                        x=gt[:, 0],
                        y=gt[:, 1],
                        mode="lines+markers",
                        line=dict(dash="dot", width=2),
                        name="GT",
                        legendgroup="GT",
                        showlegend=(track_id == 0),
                        marker=dict(symbol="star", size=8),
                        visible=True,
                    )
                )
        else:
            n_gt_traces = 0

        for epoch, tracks in enumerate(self.epoch_tracks):
            start_trace = len(fig.data)

            # --- Accumulateurs ---
            x_obs_lines, y_obs_lines = [], []
            x_obs_pts, y_obs_pts, lik_pts = [], [], []
            x_pred, y_pred = [], []
            x_est, y_est = [], []

            for track in tracks:
                obs = track.observations.numpy()
                pred = track.predictions.numpy()
                est = track.updates.numpy()
                lik = track.likelihood.numpy()

                # Lignes : avec None pour casser entre trajectoires
                x_obs_lines.extend(obs[:, 0].tolist() + [None])
                y_obs_lines.extend(obs[:, 1].tolist() + [None])

                x_pred.extend(pred[:, 0].tolist() + [None])
                y_pred.extend(pred[:, 1].tolist() + [None])

                x_est.extend(est[:, 0].tolist() + [None])
                y_est.extend(est[:, 1].tolist() + [None])

                # Marqueurs : SANS None, couleur par point
                for (x, y), l in zip(obs[:, :2], lik):
                    x_obs_pts.append(x)
                    y_obs_pts.append(y)
                    v = float(l) if l is not None else 0.5
                    if v != v:  # NaN check
                        v = 0.5
                    # si likelihood stockée en log-vraisemblance, remettre en [0,1] :
                    # v = torch.exp(torch.tensor(v)).item()
                    lik_pts.append(v)

            # --- Trace 1 : Obs lignes (couleur uniforme, None autorisés) ---
            fig.add_trace(
                go.Scatter(
                    x=x_obs_lines,
                    y=y_obs_lines,
                    mode="lines",
                    line=dict(color=self.colors["obs"], width=2),
                    name="Obs",
                    legendgroup="Obs",
                    showlegend=(epoch == 0),
                    visible=(epoch == 0),
                )
            )

            # --- Trace 2 : Obs points (couleur = likelihood, PAS de None) ---
            fig.add_trace(
                go.Scatter(
                    x=x_obs_pts,
                    y=y_obs_pts,
                    mode="markers",
                    marker=dict(
                        color=lik_pts,
                        colorscale="RdYlGn",
                        cmin=0.0,
                        cmax=1.0,
                        size=10,
                        showscale=False,
                    ),
                    name="Obs pts",
                    legendgroup="Obs",
                    showlegend=False,
                    visible=(epoch == 0),
                    customdata=lik_pts,
                    hovertemplate="Likelihood: %{customdata:.4f}<extra></extra>",
                )
            )

            # --- Trace 3 : Prediction (lignes pointillées) ---
            fig.add_trace(
                go.Scatter(
                    x=x_pred,
                    y=y_pred,
                    mode="lines",
                    line=dict(color=self.colors["pred"], dash="dot"),
                    name="Pred",
                    legendgroup="Pred",
                    showlegend=(epoch == 0),
                    visible=(epoch == 0),
                )
            )

            # --- Trace 4 : Update ---
            fig.add_trace(
                go.Scatter(
                    x=x_est,
                    y=y_est,
                    mode="lines",
                    line=dict(color=self.colors["update"], width=3),
                    name="Update",
                    legendgroup="Update",
                    showlegend=(epoch == 0),
                    visible=(epoch == 0),
                )
            )

            trace_per_epoch.append((start_trace, len(fig.data)))

        # ===== Slider par epoch =====
        for epoch, (start, end) in enumerate(trace_per_epoch):
            visible = [False] * len(fig.data)

            # garder les GT visibles
            for i in range(n_gt_traces):
                visible[i] = True

            # afficher uniquement l'epoch sélectionnée
            for i in range(start, end):
                visible[i] = True

            steps.append(
                dict(
                    method="update",
                    args=[{"visible": visible}, {"title": f"Epoch {epoch}"}],
                    label=str(epoch),
                )
            )

        fig.update_layout(
            sliders=[dict(active=len(steps) - 1, steps=steps)],
            title="Trajectoires",
            xaxis_title="X",
            yaxis_title="Y",
            width=1400,
            height=900,
            legend=dict(groupclick="togglegroup"),
        )

        return fig
    
    def generate_loss_figure(self):

        fig_loss = go.Figure()
        fig_prob = go.Figure()


        n_epochs = len(self.epoch_tracks)

        # ===== Loss globale par batch =====
        for epoch in range(n_epochs):

            fig_loss.add_trace(
                go.Scatter(
                    x=np.arange(len(self.epoch_batch_losses[epoch])),
                    y=self.epoch_batch_losses[epoch],
                    mode="lines+markers",
                    name=f"Epoch {epoch}",
                )
            )

        fig_loss.update_layout(
            title="Loss d'entraînement par batch",
            xaxis_title="Batch",
            yaxis_title="Loss",
        )

        # ===== Likelihood des trajectoires suivies =====
        for epoch in range(n_epochs):

            for track_id, track in enumerate(self.epoch_tracks[epoch]):

                fig_prob.add_trace(
                    go.Scatter(
                        x=np.arange(len(track.likelihood)),
                        y=track.likelihood.numpy(),
                        mode="lines",
                        name=f"Epoch {epoch} - Cell {track_id}",
                        legendgroup=f"epoch{epoch}",
                        showlegend=(track_id == 0),
                    )
                )

        fig_prob.update_layout(
            title="Likelihood des points de chaque trajectoire",
            xaxis_title="Frame",
            yaxis_title="Likelihood",
        )

        return fig_loss, fig_prob


    def generate_threshold_figure(self):

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=np.arange(len(self.restart_threshold)),
                y=self.restart_threshold,
                mode="lines+markers",
                name="Restart threshold",
            )
        )

        fig.update_layout(
            title="Evolution du seuil de reset Kalman",
            xaxis_title="Epoch",
            yaxis_title="Likelihood threshold",
            width=1000,
            height=400,
        )

        return fig



class SimpleCallback(L.Callback):
    """
    Collecte uniquement. Les figures se font APRES l'entrainement,
    avec les fonctions generate_* ci-dessous (dans un notebook par exemple).

    - self.loss_records : [{epoch, batch, loss}]  (perte de la sequence suivie, j=0)
    - self.all_tracks   : [(epoch, batch, [TrackHistory, ...])]
    - self.thresholds   : [float]  (restart_threshold par epoch)
    """

    def __init__(self):
        super().__init__()
        self.loss_records = []
        self.all_tracks = []
        self.thresholds = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        outputs = outputs if isinstance(outputs, dict) else {}

        seq_loss = outputs.get("loss", None)
        tracks = outputs.get("tracks", None)

        if seq_loss is not None:
            self.loss_records.append({
                "epoch": trainer.current_epoch,
                "batch": batch_idx,
                "loss": float(seq_loss),
            })

        if tracks is not None:
            self.all_tracks.append((trainer.current_epoch, batch_idx, tracks))




class VisualizationCallback(Callback):

    def __init__(self, save_dir="visualization"):
        super().__init__()
        self.save_dir = Path(save_dir)

    def on_train_epoch_end(self, trainer, pl_module):

        if not hasattr(pl_module, "visualization_data"):
            return

        epoch = trainer.current_epoch
        epoch_dir = self.save_dir / f"epoch_{epoch:03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)

        for j, data in enumerate(pl_module.visualization_data):

            torch.save(
                data,
                epoch_dir / f"sequence_{j:03d}.pt"
            )

        del pl_module.visualization_data

        

class MulticellCallback(L.Callback):
    def __init__(self, gt = None):
        super().__init__()
        # historique de toutes les époques
        self.epoch_tracks = []
        self.colors = {
            "obs": "blue",
            "pred": "red",
            "update": "green"
        }
        self.batch_losses = []
        self.epoch_batch_losses = []
        if gt is not None :
            self.gt = load_gt(gt, (512, 512) )
        else:
            self.gt = None
        
        self.restart_threshold = []


    def on_train_epoch_start(self, trainer, pl_module):
        self.current_tracks = []   
        self.batch_losses = []
     
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx == 0:      # on ne suit que la première séquence
            self.current_tracks = outputs["tracks"]
        self.batch_losses.append(outputs["loss"].item())


    def on_train_epoch_end(self, trainer, pl_module):
        self.restart_threshold.append(pl_module.restart_threshold)
        self.epoch_tracks.append(self.current_tracks)
        self.epoch_batch_losses.append(self.batch_losses.copy())

        # Génération des figures
        traj_fig = self.generate_trajectory_figure()
        loss_fig, prob_fig = self.generate_loss_figure()
        threshold_fig = self.generate_threshold_figure()


        # HTML complet
        total_html = f"""
        <html>
            <body style="display:flex; flex-direction:column; gap:40px;">
                <h2>Trajectoires</h2>
                {pio.to_html(traj_fig, include_plotlyjs='cdn', full_html=False)}

                <h2>Fonction de coût</h2>
                {pio.to_html(loss_fig, include_plotlyjs=False, full_html=False)}

                <h2>treshold</h2>
                {pio.to_html(threshold_fig, include_plotlyjs=False, full_html=False)}
            </body>
        </html>
        """
                # <h2>Likelihood</h2>
                # {pio.to_html(prob_fig, include_plotlyjs=False, full_html=False)}
                
        html_path = os.path.join(
            pl_module.logger.log_dir,
            "training_figures.html",
        )

        with open(html_path, "w") as f:
            f.write(total_html)
        
        # html_path = os.path.join("html_visualizations","training_figures.html",)

        # with open(html_path, "w") as f:
        #     f.write(total_html)
    
    def generate_trajectory_figure(self):

        fig = go.Figure()
        steps = []
        trace_per_epoch = []
        if self.gt is not None:
            n_gt_traces = len(self.gt)
            # ===== GT (une seule fois) =====
            for track_id, gt in enumerate(self.gt):

                gt = gt.numpy()

                fig.add_trace(
                    go.Scatter(
                        x=gt[:,0],
                        y=gt[:,1],
                        mode="lines+markers",
                        line=dict(
                            dash="dot",
                            width=2
                        ),        
                        name="GT",
                        legendgroup="GT",
                        showlegend=(track_id == 0),

                        marker=dict(
                            symbol="star",
                            size=8
                        ),
                        # toujours visible
                        visible=True
                    )
            )

        for epoch, tracks in enumerate(self.epoch_tracks):
            x_obs, y_obs, x_pred, y_pred, x_est, y_est = [], [], [], [], [], [] 
            start_trace = len(fig.data)
            for track_id, track in enumerate(tracks):

                obs = track.observations.numpy()
                pred = track.predictions.numpy()
                est = track.updates.numpy()
                likelihood = track.likelihood.numpy()
                
                x_obs.extend(obs[:,0].tolist() + [None])
                y_obs.extend(obs[:,1].tolist() + [None])
                x_pred.extend(pred[:,0].tolist() + [None])
                y_pred.extend(pred[:,1].tolist() + [None])
                x_est.extend(est[:,0].tolist() + [None])
                y_est.extend(est[:,1].tolist() + [None])


            # Observations
            fig.add_trace(
                go.Scatter(
                    x=x_obs,
                    y=y_obs,
                    mode="markers+lines",
                    marker=dict(
                        color=likelihood,
                        colorscale="RdYlGn",
                        size=10,
                        showscale=False,
                    ),
                    line=dict(color=self.colors["obs"], width=2),
                    name="Obs",
                    legendgroup="Obs",
                    showlegend=(track_id == 0),

                    visible=(epoch==0),
                    customdata=likelihood,
                    hovertemplate=(
                        "Likelihood: %{customdata:.4f}"
                        "<extra></extra>"
                    ),
                )
            )

            # Prediction
            fig.add_trace(
                go.Scatter(
                    x=x_pred,
                    y=y_pred,
                    mode="lines",
                    line=dict(color=self.colors["pred"], dash="dot"),

                    name="Pred",
                    legendgroup="Pred",
                    showlegend=(track_id == 0),

                    visible=(epoch==0),
                )
            )

            # Update
            fig.add_trace(
                go.Scatter(
                    x=x_est,
                    y=y_est,
                    mode="lines",
                    line=dict(color=self.colors["update"], width=3),
                    name="Update",
                    legendgroup="Update",
                    showlegend=(track_id == 0),
                    visible=(epoch==0),
                )
            )

            trace_per_epoch.append((start_trace, len(fig.data)))

        for epoch, (start, end) in enumerate(trace_per_epoch):

            visible = [False] * len(fig.data)

            # garder les GT visibles
            if self.gt is not None:
                for i in range(n_gt_traces):
                    visible[i] = True

            # afficher uniquement l'epoch sélectionnée
            for i in range(start, end):
                visible[i] = True

            steps.append(
                dict(
                    method="update",
                    args=[
                        {"visible": visible},
                        {"title": f"Epoch {epoch}"}
                    ],
                    label=str(epoch)
                )
            )
        fig.update_layout(

            sliders=[dict(
                active=len(steps)-1,
                steps=steps
            )],

            title="Trajectoires",

            xaxis_title="X",

            yaxis_title="Y",

            width=1400,

            height=900,
            legend=dict( groupclick="togglegroup"),
        )

        return fig
    
    def generate_loss_figure(self):

        fig_loss = go.Figure()
        fig_prob = go.Figure()


        n_epochs = len(self.epoch_tracks)

        # ===== Loss globale par batch =====
        for epoch in range(n_epochs):

            fig_loss.add_trace(
                go.Scatter(
                    x=np.arange(len(self.epoch_batch_losses[epoch])),
                    y=self.epoch_batch_losses[epoch],
                    mode="lines+markers",
                    name=f"Epoch {epoch}",
                )
            )

        fig_loss.update_layout(
            title="Loss d'entraînement par batch",
            xaxis_title="Batch",
            yaxis_title="Loss",
        )

        # ===== Likelihood des trajectoires suivies =====
        for epoch in range(n_epochs):

            for track_id, track in enumerate(self.epoch_tracks[epoch]):

                fig_prob.add_trace(
                    go.Scatter(
                        x=np.arange(len(track.likelihood)),
                        y=track.likelihood.numpy(),
                        mode="lines",
                        name=f"Epoch {epoch} - Cell {track_id}",
                        legendgroup=f"epoch{epoch}",
                        showlegend=(track_id == 0),
                    )
                )

        fig_prob.update_layout(
            title="Likelihood des points de chaque trajectoire",
            xaxis_title="Frame",
            yaxis_title="Likelihood",
        )

        return fig_loss, fig_prob


    def generate_threshold_figure(self):

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=np.arange(len(self.restart_threshold)),
                y=self.restart_threshold,
                mode="lines+markers",
                name="Restart threshold",
            )
        )

        fig.update_layout(
            title="Evolution du seuil de reset Kalman",
            xaxis_title="Epoch",
            yaxis_title="Likelihood threshold",
            width=1000,
            height=400,
        )

        return fig
