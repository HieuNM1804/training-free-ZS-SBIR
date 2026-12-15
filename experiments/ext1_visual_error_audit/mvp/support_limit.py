"""Closed-form Euclidean projection of the sketch attention marginal to a support limit."""
import torch


def count(p):
    return p.square().sum(-1, keepdim=True).reciprocal()


def project(m, target, evidence):
    """Nearest simplex vector with inverse squared norm equal to target <= count(m)."""
    p = m.clone()
    adjust = (target < count(m)).squeeze(-1)
    a, t = m[adjust], target[adjust]
    if not len(a):
        return p
    v = a.sort(-1, descending=True).values
    k = torch.arange(1, m.shape[1]+1, device=m.device, dtype=m.dtype)
    mu = v.cumsum(-1) / k
    var = (v.square().cumsum(-1) / k - mu.square()).clamp_min(0)
    theta = mu - (t*var / torch.where(k>t, k-t, torch.ones_like(t))).sqrt()
    nxt = torch.cat((v[:, 1:], torch.zeros_like(v[:, :1])), 1)
    ok = (k > t) & (theta < v) & (theta >= nxt)
    threshold = theta.gather(1, ok.to(torch.int64).argmax(1, keepdim=True))
    q = (a-threshold).clamp_min(0)
    q = q / q.sum(-1, keepdim=True).clamp_min(torch.finfo(a.dtype).tiny)
    # A tied top group can accommodate the entire target. Maximize alignment
    # to evidence within that face, breaking remaining ties by original order.
    for j in torch.where(~ok.any(-1))[0].tolist():
        ids = torch.where(a[j] == v[j, 0])[0]
        if t[j].item() > len(ids) + 1e-10:
            raise ArithmeticError("No admissible active set")
        y = evidence[adjust][j, ids]
        ids = ids[y.argsort(descending=True, stable=True)]
        q[j].zero_()
        while len(ids) > 0:
            u = evidence[adjust][j, ids]
            delta = u - u.mean()
            if not torch.any(u != u[0]):
                delta.zero_()
                delta[0] = 1
                delta -= delta.mean()
            radius = (1/t[j]-1/len(ids)).clamp_min(0).sqrt()
            mass = 1/len(ids) + radius * delta / delta.norm().clamp_min(1e-30)
            if mass.min() >= -1e-12:
                q[j, ids] = mass.clamp_min(0)
                break
            ids = ids[:-1]
    p[adjust] = q
    return p


def limited(attention, edge):
    a = attention.double()
    m = a.mean(1)
    m = m / m.sum(1, keepdim=True)
    raw = edge.double()
    total = raw.sum(1, keepdim=True)
    e = torch.where(total > 0, raw / total.clamp_min(1e-30), torch.full_like(raw, 1/raw.shape[1]))
    target = torch.minimum(count(e), count(m))
    p = project(m, target, e)
    assert p.min() >= 0 and torch.isfinite(p).all()
    torch.testing.assert_close(count(p), target, rtol=0, atol=1e-7)
    torch.testing.assert_close(p.sum(1), torch.ones_like(p[:, 0]), rtol=0, atol=1e-10)
    weights = a * (p / m.clamp_min(1e-300))[:, None, :]
    diagnostic = torch.cat((count(m), count(e), count(p), (p>0).sum(1, keepdim=True),
                            (p-m).abs().sum(1, keepdim=True)/2), 1)
    return weights.to(attention), diagnostic
