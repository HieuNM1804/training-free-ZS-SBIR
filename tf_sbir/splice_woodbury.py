"""SpLiCE ADMM with an algebraically equivalent feature-space linear solve."""
import torch


@torch.inference_mode()
def decompose(features, dictionary, penalty, batch_size=2048):
    rho = 5.
    factor = torch.linalg.cholesky(torch.eye(dictionary.shape[1], device=features.device) +
                                  (2/rho)*(dictionary.T@dictionary))
    outputs, trace = [], []
    for first in range(0,len(features),batch_size):
        image = features[first:first+batch_size]
        z = image.new_zeros(len(image),len(dictionary))
        u = torch.zeros_like(z)
        for iteration in range(2000):
            previous = z
            base = z-u
            residual = image-base@dictionary
            solved = torch.cholesky_solve(residual.T,factor).T
            x = base+(2/rho)*(solved@dictionary.T)
            z = (x+u-penalty/rho).clamp_min(0)
            u = u+x-z
            if iteration%20==19:
                primal = (x-z).norm(dim=1).max()
                dual = (rho*(z-previous)).norm(dim=1).max()
                if max(primal,dual)<2e-5:
                    break
                if len(dictionary)>1000 and iteration%100==99:
                    gradient=2*(z@dictionary-image)@dictionary.T+penalty
                    violation=max(float(gradient.clamp(max=0).abs().max()),float((gradient*z).abs().max()))
                    if violation<1e-4:
                        break
        gradient = 2*(z@dictionary-image)@dictionary.T+penalty
        kkt = max(float(gradient.clamp(max=0).abs().max()),float((gradient*z).abs().max()))
        if not torch.isfinite(z).all() or kkt>1e-3:
            raise ValueError(f'Invalid sparse solve, KKT {kkt}')
        outputs.append(z.cpu())
        row=dict(start=first,count=len(image),iterations=iteration+1,primal=float(primal),
                 dual=float(dual),kkt=kkt,mean_active=float((z>1e-6).float().sum(1).mean()))
        trace.append(row)
        print('batch',first,len(features),iteration+1,kkt,flush=True)
    return torch.cat(outputs),trace
