"""Batched nonnegative sparse recovery using the upstream SpLiCE ADMM step."""
import torch
from admm import ADMM


@torch.inference_mode()
def decompose(features, dictionary, penalty, batch_size=2048):
    solver = ADMM(rho=5., l1_penalty=penalty, tol=1e-6, max_iter=2000, device=features.device)
    count = len(dictionary)
    system = 2 * dictionary @ dictionary.T + 5 * torch.eye(count, device=features.device)
    factor = torch.linalg.cholesky(system)
    outputs, report = [], []
    for start in range(0, len(features), batch_size):
        image = features[start:start+batch_size]
        projected = dictionary @ image.T
        z = torch.zeros_like(projected)
        u = torch.zeros_like(projected)
        for iteration in range(2000):
            old = z
            x, z, u = solver.step(projected, factor, z, u)
            primal = (x-z).norm(dim=0).max()
            dual = (5*(z-old)).norm(dim=0).max()
            if iteration % 20 == 19 and max(primal, dual) < 1e-6:
                break
        gradient = 2 * dictionary @ (dictionary.T @ z-image.T) + penalty
        kkt = torch.maximum(gradient.clamp(max=0).abs().max(), (gradient*z).abs().max())
        assert z.min() >= 0 and torch.isfinite(z).all()
        outputs.append(z.T)
        report.append(dict(start=start, count=len(image), iterations=iteration+1,
                           primal=float(primal), dual=float(dual), kkt=float(kkt),
                           mean_active=float((z>1e-6).float().sum(0).mean())))
    return torch.cat(outputs), report
