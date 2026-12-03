"""Choose one pixel-defined broken-continuity contrast, without model or labels."""
import torch


def connected(a, b, dr, dc):
    if dr == 1: u, v = a[-1], b[0]
    elif dr == -1: u, v = a[0], b[-1]
    elif dc == 1: u, v = a[:, -1], b[:, 0]
    else: u, v = a[:, 0], b[:, -1]
    # Eight-connected dark pixels across the shared boundary.
    return bool((u & v).any() or (u[1:] & v[:-1]).any() or (u[:-1] & v[1:]).any())


def select(raw):
    assert raw.device.type == 'cpu' and raw.dtype == torch.uint8
    gray = raw.float().mean(1)
    dark = gray < 128
    patches = dark.unfold(1, 32, 32).unfold(2, 32, 32).reshape(-1, 49, 32, 32)
    order = torch.randperm(49, generator=torch.Generator().manual_seed(137)).tolist()
    result = []
    for ps in patches:
        found = None
        counts = ps.flatten(1).sum(-1)
        for target in order:
            if not counts[target]: continue
            r, c = divmod(target, 7); a = ps[target]
            rotated = [a.rot90(1, (0, 1)), a.rot90(3, (0, 1))]
            yes, no = [], []
            for dr, dc in [(-1, 0), (0, -1), (0, 1), (1, 0)]:
                rr, cc = r+dr, c+dc
                if not (0 <= rr < 7 and 0 <= cc < 7): continue
                n = 7*rr+cc
                if not counts[n]: continue
                if any(connected(z, ps[n], dr, dc) for z in rotated): continue
                (yes if connected(a, ps[n], dr, dc) else no).append(n)
            if yes and no:
                # Both controls are one grid step from target; match ink amount without labels.
                cy, cn = min(((i, j) for i in yes for j in no),
                             key=lambda ij:(abs(int(counts[ij[0]])-int(counts[ij[1]])), ij))
                found = [target, cy, cn, int(counts[target]), int(counts[cy]), int(counts[cn])]
                break
        result.append(found if found is not None else [-1, -1, -1, 0, 0, 0])
    return torch.tensor(result, dtype=torch.long)


def rotate_target(pixels, selected, turns):
    out = pixels.clone()
    for i, row in enumerate(selected):
        if row[0] < 0: continue
        r, c = divmod(int(row[0]), 7)
        patch = pixels[i, :, 32*r:32*(r+1), 32*c:32*(c+1)]
        out[i, :, 32*r:32*(r+1), 32*c:32*(c+1)] = patch.rot90(turns, (-2, -1))
    return out
