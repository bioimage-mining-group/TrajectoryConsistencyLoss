import torch

class WeightedKalmanLikelihoodLossBatched(torch.nn.Module):
    def __init__(self, kalman_filter, weights=(1.0, 1.0, 0.05)):
        super().__init__()
        self.kalman_filter = kalman_filter
        # register_buffer permet de déplacer automatiquement les poids sur le GPU avec le modèle
        weights_tensor = torch.as_tensor(weights, dtype=torch.float32)
        self.register_buffer("weights", weights_tensor)

    def forward(self, centroids, x, p, mask):
        likelihood, lik_components =  self.kalman_filter.detailed_estimated_likelihood_batched(centroids, x, p)

        # self.weights a la forme (m,) -> lik_components * self.weights
        weighted_components = lik_components * self.weights  # (B, m)
        # 3. Somme sur les dimensions observables (X, Y, Aire)
        weighted_log_lik = weighted_components.sum(dim=-1)  # (B,)
        likelihood_weighted = weighted_log_lik * mask  # ne prendre en compte que les étapes valides
        return - likelihood_weighted.sum(), -likelihood_weighted, weighted_log_lik


