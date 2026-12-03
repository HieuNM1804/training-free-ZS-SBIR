# Source: SuleBai/SC-CLIP, commit f2ea2e2c28d2a9cdacd17327d6ab0ebdd2c8945e, clip/model.py
import torch

def lof_pytorch(x, n_neighbors=30, contamination=0.05):
    distances = torch.norm(x[:, None] - x[None, :], dim=2, p=2) ** 2

    knn_distances, knn_indices = torch.topk(distances, k=n_neighbors+1, largest=False)
    knn_distances, knn_indices = knn_distances[:, 1:], knn_indices[:, 1:]

    k_distances = knn_distances[:, -1].unsqueeze(1).expand_as(knn_distances)
    reach_distances = torch.max(knn_distances, k_distances)

    LRD = n_neighbors / torch.nan_to_num(reach_distances.mean(dim=1), nan=1e-6)

    LRD_ratios = LRD[knn_indices] / LRD.unsqueeze(1)
    LOF_scores = LRD_ratios.mean(dim=1)

    threshold = torch.quantile(LOF_scores.to(torch.float32), 1 - contamination)

    outlier_mask = LOF_scores > threshold
    outlier_indices = torch.where(outlier_mask)[0]

    return outlier_indices, LOF_scores
