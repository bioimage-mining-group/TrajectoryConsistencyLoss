import torch
import math


class TorchBatchKalmanFilter:
    def __init__(
        self,
        F=torch.zeros((4, 4)),
        H=torch.zeros((2, 4)),
        Q=torch.zeros((4, 4)),
        R=torch.zeros((2, 2)),
        device="cpu",
        dtype=torch.float32,
        model_type = "directed"
    ):
        self.device = device
        self.dtype = dtype

        # Matrices du modèle (partagées pour tout le batch)
        self.F = torch.as_tensor(F, dtype=dtype, device=device)   # (n, n)
        self.H = torch.as_tensor(H, dtype=dtype, device=device)   # (m, n)
        self.Q = torch.as_tensor(Q, dtype=dtype, device=device)   # (n, n)
        self.R = torch.as_tensor(R, dtype=dtype, device=device)   # (m, m)

        # Dimensions
        self.n = self.F.shape[0]
        self.m = self.H.shape[0]
        self.model_type = model_type

    def initialisation(self, tracks, t, lengths, mask=None, dt=1.0, P=None, reverse=False):
        
        if self.model_type == "directed":
            x, P = self.initialisation_with_area_batched( tracks, t, lengths, mask=mask, dt=dt, P=P, reverse=reverse)
        elif self.model_type == "brownian":
            x, P = self.initialisation_with_area_batched_brownian( tracks, t, lengths, mask=mask, P=P)
        else:
            raise ValueError(
                f"Unsupported model_type {self.model_type!r}; "
                "expected 'directed' or 'brownian'."
            )
        return x, P

    
    def initialisation_with_area_no_speed(self, batch, i, dt=1.0, P=None):
        """
        Initialise x et P à l'aide des segmentations effectuée.
        batch: (B, coord_dim) (B, 2)
        """
        
        # Position
        pos = batch[i, :2]

        # Aire
        area = batch[i, 2]

        x = torch.zeros((1, self.n), dtype=self.dtype, device=self.device)  # (B, n)
        x[0, 0:2] = pos
        x[0,2] = area         # vitesse initiale

        # P
        if P is None:
            P = torch.diag(
                torch.tensor(
                    [
                        1.0,
                        1.0,  # incertitude pos (x, y)
                        0.5,  # incertitude initiale sur area (~forte incertitude)
                    ],
                    dtype=self.dtype, device=self.device
                )
            )
        return x, P
    
    def initialisation_with_area_batched(
        self, tracks, t, lengths, mask=None,
        dt=1.0, P=None, window=5, reverse=False
        ):
        N, T_max, _ = tracks.shape
        device = tracks.device
        dtype = tracks.dtype

        if mask is None:
            mask = torch.ones(N, dtype=torch.bool, device=device)

        # 1. Position et aire initiales
        pos = tracks[:, t, :2]
        area = tracks[:, t, 2]

        # 2. Nombre d'observations disponibles
        if reverse:
            window = min(window, t + 1)
            n_points = torch.full_like(lengths, window)
        else:
            window = min(window, T_max - t)
            n_points = (lengths - t).clamp(min=0, max=window)

        # 3. Estimation de la vitesse par régression linéaire
        vel = torch.zeros((N, 2), dtype=dtype, device=device)

        for k in range(2, window + 1):

            valid = mask & (n_points == k)

            if not valid.any():
                continue

            times = torch.arange(k, device=device, dtype=dtype) * dt
            times = times - times.mean()

            if reverse:
                positions = tracks[valid, t-k+1:t+1, :2].flip(dims=[1])
            else:
                positions = tracks[valid, t:t+k, :2]

            vel[valid] = (
                positions * times[None, :, None]
            ).sum(dim=1) / times.square().sum()

        # 4. Assemblage de l'état
        x = torch.zeros((N, self.n), dtype=dtype, device=device)

        x[:, :2] = pos
        x[:, 2:4] = vel
        x[:, 4] = area

        # 5. Covariance initiale
        if P is None:
            p_diag = torch.tensor(
                [1.0, 1.0, 1.0, 1.0, 0.5],
                dtype=dtype, device=device
            )
            P = torch.diag(p_diag)

        if P.ndim == 2:
            P = P.unsqueeze(0).expand(N, -1, -1).clone()

        return x, P



    def initialisation_with_area_batched_brownian(self, tracks, t, lengths, mask=None, P=None):
        """
        Version brownienne de initialisation_with_area_batched :
        état [y, x, area], pas de composante de vitesse.

        Args:
            tracks:  (N, T_max, obs_dim) avec obs_dim >= 3 (y, x, area)
            t:       int, l'indice temporel courant
            lengths: (N,) tensor int, longueur réelle de chaque trajectoire
            mask:    (N,) tensor bool optionnel, True pour les tracks à initialiser
            P:       (n, n) ou (N, n, n)

        Returns:
            x: (N, n)     - états initiaux   (n = 3)
            P: (N, n, n)  - covariances initiales
        """
        N, T_max, _ = tracks.shape
        device = tracks.device
        dtype = tracks.dtype

        if mask is None:
            mask = torch.ones(N, dtype=torch.bool, device=device)

        # 1. Position et Aire au temps t : (N, 2) et (N,)
        pos = tracks[:, t, :2]
        area = tracks[:, t, 2]

        # 2. Assemblage du vecteur d'état x : (N, 3)
        x = torch.zeros((N, 3), dtype=dtype, device=device)
        x[:, 0:2] = pos
        x[:, 2]   = area

        # 3. Covariance P : (N, 3, 3)
        if P is None:
            p_diag = torch.tensor([1.0, 1.0, 0.5], dtype=dtype, device=device)
            P_base = torch.diag(p_diag)                     # (3, 3)
            P = P_base.unsqueeze(0).expand(N, -1, -1).clone()  # (N, 3, 3)
        elif P.ndim == 2:
            P = P.unsqueeze(0).expand(N, -1, -1).clone()

        return x, P


    def initialisation_with_area(self, batch, i, dt=1.0, P=None):
        """
        Initialise x et P à l'aide des segmentations effectuée.
        batch: (B, coord_dim) (B, 2)
        """
        
        # Position
        pos = batch[i, :2]

        # Aire
        area = batch[i, 2]

        if batch.shape[0] > 1 and i < batch.shape[0] - 1:
            vel = (batch[1 +i, :2] - batch[i, :2]) / dt  # (1, 2)
        elif batch.shape[0] > 1 and i > 0:
            vel = (batch[i, :2] - batch[i - 1, :2]) / dt  # (1, 2)
        else:
            vel = torch.zeros_like(batch[0, :2])     # (1, 2)
        x = torch.zeros((1, self.n), dtype=self.dtype, device=self.device)  # (B, n)
        x[0, 0:2] = pos
        x[0, 2:4] = vel
        x[0, 4] = area         # vitesse initiale

        # P
        if P is None:
            P = torch.diag(
                torch.tensor(
                    [
                        1.0,
                        1.0,  # incertitude pos (x, y)
                        1.0,
                        1.0,  # incertitude vitesse (vx, vy)
                        0.5,  # incertitude initiale sur area (~forte incertitude)
                    ],
                    dtype=self.dtype, device=self.device
                )
            )
        return x, P
    

    def predict(self, x, P):
        """
        Prédiction du prochain état et covariance pour le batch.
        x: (B, n), P: (B, n, n)
        """
        x_pred = self.F @ x.view(-1)                 # (B, n)
        P_pred = self.F @ P @ self.F.T + self.Q  # (B, n, n)
        return x_pred, P_pred
    
    def update(self, x_pred, P_pred, obs):
        """
        Mise à jour pour une seule trajectoire.
        obs: (coord_dim,)
        x_pred: (n,)
        P_pred: (n,n)
        """

        # reshape obs si nécessaire
        obs = obs.view(-1)  # (m,)
        x_pred = x_pred.view(-1)  # (n,)
        P_pred = P_pred.view(self.n, self.n)  # (n, n)

        # innovation
        innov = obs - self.H @ x_pred  # (m,)
        innov = innov.view(self.m, 1)       # (m,1)

        # innovation covariance
        S = self.H @ P_pred @ self.H.T + self.R  # (m,m)

        K =  torch.linalg.solve(S.T, (P_pred @ self.H.T).T).T  # (n,m)
        # K = torch.linalg.solve(S, P_pred @ self.H.T)

        # mise à jour
        x_up = x_pred + (K @ innov).view(-1)  # (n,)
        P_up = (torch.eye(self.n, device=self.device) - K @ self.H) @ P_pred  # (n,n)

        return x_up, P_up, K
    
    def predict_batched(self, x, P):
        """
        Prédiction du prochain état et covariance pour le batch.
        x: (B, n), P: (B, n, n)
        """
        x_pred =(self.F @ x.unsqueeze(-1)).squeeze(-1)
        P_pred = self.F @ P @ self.F.T + self.Q  # (B, n, n)
        return x_pred, P_pred



    def update_batched(self, x_pred, P_pred, obs):
        """
        Mise à jour pour une seule trajectoire.
        obs: (coord_dim,)
        x_pred: (n,)
        P_pred: (n,n)
        """



        # innovation
        innov = obs - x_pred @ self.H.T   # (m,)

        # innovation covariance
        S = self.H @ P_pred @ self.H.T + self.R  # (m,m)

        K = torch.linalg.solve(S.transpose(-1, -2), (P_pred @ self.H.T).transpose(-1, -2)).transpose(-1, -2)  # (N, n, m)

        # mise à jour
        x_up = x_pred + (K @ innov.unsqueeze(-1)).squeeze(-1)  # (n,)
        I = torch.eye(self.n, device=self.device, dtype=P_pred.dtype ) # (1, n, n)
        P_up = (I - K @ self.H) @ P_pred  # (n,n)

        return x_up, P_up, K
    

    def estimated_likelihood(self, observation, x_pred, P_pred):
        """
        Log-vraisemblance pour le batch.
        observation: (B, m)
        x_pred: (B, n)
        P_pred: (B, n, n)
        """
        # print("observation shape", observation.shape)
        # print("x_pred shape", x_pred.shape)
        # print("H.T shape",self.H.T.shape)
        

        innov = observation - (x_pred @ self.H.T)  # (B, m)
        innov = innov.unsqueeze(-1)                # (B, m, 1)

        S = self.H @ P_pred @ self.H.T + self.R   # (B, m, m)
        y = torch.linalg.solve(S, innov)          # (B, m, 1)
        d2 = (innov.transpose(-1, -2) @ y).squeeze()  # (B,)

        sign, logdet = torch.linalg.slogdet(S)       # (B,)
        m = observation.shape[1]

        log_likelihood = -0.5 * (
            m * torch.log(torch.tensor(2 * math.pi, device=self.device, dtype=self.dtype))
            + logdet
            + d2
        )

        return log_likelihood  # (B,)
        

    def detailed_estimated_likelihood_batched(self, observations, x_preds, P_preds):
        """
        Calcule la log-vraisemblance vectorisée pour des trajectoires entières.
        
        Args:
            observations: (N, T, m)  - Centroïdes réels
            x_preds:      (N, T, n)  - États prédits par le filtre
            P_preds:      (N, T, n, n) - Covariances prédites
            
        Returns:
            log_likelihood:     (N, T)    - Vraisemblance scalaire par pas
            log_lik_components: (N, T, m) - Vraisemblance décomposée par variable
        """
        N, T, m = observations.shape
        n = x_preds.shape[-1]

        # 1. On aplatit les dimensions (N, T) en un seul grand batch de taille N*T
        obs_flat = observations.reshape(N * T, m)
        x_flat = x_preds.reshape(N * T, n)
        P_flat = P_preds.reshape(N * T, n, n)

        # 2. On appelle la méthode unitaire/batch existante (qui gère déjà le 2D)
        log_lik_flat, log_comp_flat = self.detailed_estimated_likelihood(obs_flat, x_flat, P_flat)

        # 3. On reforme les dimensions de trajectoire (N, T)
        log_likelihood = log_lik_flat.reshape(N, T)
        log_lik_components = log_comp_flat.reshape(N, T, m)

        return log_likelihood, log_lik_components

    def detailed_estimated_likelihood(self, observation, x_pred, P_pred):
        """
        Log-vraisemblance détaillée pour le batch avec accès aux composantes d'innovation.
        observation: (B, m)
        x_pred:      (B, n)
        P_pred:      (B, n, n)
        Retourne:
            log_likelihood:     (B,)    -> Log-vraisemblance totale scalaire par cellule
            innov_components:   (B, m)  -> Innovations brutes [nu_x, nu_y, nu_area]
            d2_components:      (B, m)  -> Coûts de Mahalanobis individuels [nu_x^2/S_xx, ...]
            log_lik_components: (B, m)  -> Log-vraisemblance décomposée par variable
        """

        B, m = observation.shape
        # 1. Innovation brute (B, m) et (B, m, 1)
        innov = observation - (x_pred @ self.H.T)  # (B, m)
        innov_vec = innov.unsqueeze(-1)            # (B, m, 1)

        # 2. Covariance d'innovation S (B, m, m)
        S = self.H @ P_pred @ self.H.T + self.R    # (B, m, m)

        # 3. Résolution S^-1 * innov pour le terme global d2
        y = torch.linalg.solve(S, innov_vec)       # (B, m, 1)
        
        # d2_components : (B, m) -> contribution de chaque observation [nu_i * (S^-1 * nu)_i]
        # (Pour S diagonale, correspond exactement à nu_i^2 / S_ii)
        d2_components = (innov * y.squeeze(-1))    # (B, m)
        d2_total = d2_components.sum(dim=-1)       # (B,)

        # 4. Log-déterminant global et termes constants
        sign, logdet = torch.linalg.slogdet(S)     # (B,)
        const_2pi = torch.log(torch.tensor(2 * math.pi, device=self.device, dtype=self.dtype))

        # 5. Log-vraisemblance totale (B,)
        log_likelihood = -0.5 * (m * const_2pi + logdet + d2_total)

        # 6. Log-vraisemblance décomposée par variable (B, m)
        # On utilise les termes diagonaux de S pour attribuer le logdet à chaque composante :
        S_diag = torch.diagonal(S, dim1=-2, dim2=-1)  # (B, m)
        # log_lik_components = -d2_components
        log_lik_components = -0.5 * (const_2pi + torch.log(S_diag) + d2_components)

        # print("one element :",log_lik_components.shape)
        # print("one element :",log_likelihood.shape)

        # print(log_lik_components)
        return log_likelihood, log_lik_components


    def real_likelihood(self, observation, x_true):
        """
        Log-vraisemblance "réelle" (si x_true connue)
        observation, x_true: (B, m)
        """
        innov = (observation - x_true).unsqueeze(-1)  # (B, m, 1)
        y = torch.linalg.solve(self.R, innov)         # (B, m, 1)
        d2 = (innov.transpose(-1, -2) @ y).squeeze()  # (B,)

        sign, logdet = torch.linalg.slogdet(self.R)
        m = observation.shape[1]

        log_likelihood = -0.5 * (
            m * torch.log(torch.tensor(2 * math.pi, device=self.device, dtype=self.dtype))
            + logdet
            + d2
        )

        return log_likelihood  # (B,)
