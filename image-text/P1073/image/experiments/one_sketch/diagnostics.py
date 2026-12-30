import numpy as np
def boundary(x):
    fg = np.any(x != 255, axis=2)
    mirrored = np.zeros_like(fg)
    for sl in (slice(1,17), slice(-17,-1)):
        mirrored[sl,:] = mirrored[:,sl] = True
    return int(fg.sum()-fg[16:-16,16:-16].sum()), int((mirrored & fg).sum())


