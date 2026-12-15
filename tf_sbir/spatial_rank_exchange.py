"""Hold the entire sorted spectrum or the word order fixed under an exchange."""

import torch
from torch.nn import functional as F

from tf_sbir.spatial_evidence_crossover import evidence


KEYS = ("pp", "py", "yp", "yy", "uniform", "top_p", "top_y", "linear", "direction", "radius",
        "pp_native", "py_native", "yp_native", "yy_native")


def views(x):
    out = {}
    for name, i in (("locked", None), ("native", 1)):
        v = x["law"][:, i if i is not None else x["locked"]].contiguous()
        spectrum, order = torch.sort(v, descending=True, stable=True, dim=1)
        rank = order.argsort(dim=1)
        out[name] = v, spectrum, rank, order[:,0]
    return out


def cross(p, y, c):
    """c is photo x sketch x word. First letter owns rank, second owns masses."""
    a, ax, ar, _ = p
    b, bx, br, _ = y
    w = ax.shape[1]
    rp = ar[None].expand(len(b), -1, -1)
    ry = br[:, None].expand(-1, len(a), -1)
    py = bx[:, None].expand(-1, len(a), w).gather(2, rp)
    yp = ax[None].expand(len(b), -1, w).gather(2, ry)
    return [(c*l).sum(-1).T for l in (a[None], py, yp, b[:, None])]


def table(q, g, p, y):
    coords = q["detail"]@g["basis"]
    c = evidence(q["detail"], g["basis"], g["profile_p"])
    z = dict(zip(KEYS[:4], cross(p["locked"], y["locked"], c), strict=True))
    z.update(zip(KEYS[10:], cross(p["native"], y["native"], c), strict=True))
    z["uniform"] = c.mean(-1).T
    z["top_p"] = c.gather(2, p["locked"][3][None,:,None].expand(len(c),-1,-1)).squeeze(-1).T
    z["top_y"] = c.gather(2, y["locked"][3][:,None,None].expand(-1,c.shape[1],-1)).squeeze(-1).T
    vector = g["profile_p"]@y["locked"][0][:,:,None]
    z["linear"] = (coords@vector).squeeze(-1).T
    z["direction"] = (coords@F.normalize(vector, dim=1)).squeeze(-1).T
    z["radius"] = coords.norm(dim=2).T
    return z
