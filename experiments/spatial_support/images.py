"""Deterministic spatial controls applied after the exact original resize."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

NAMES = ('native', 'recenter', 'tight_square', 'roundtrip')


def controls(image):
    im = image.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
    raw = np.array(im)
    support = (raw < 254).any(-1)
    yy, xx = np.where(support)
    if not len(xx):
        return {name: im for name in NAMES}, [0., 0., 0., 0., 0.]
    x0, y0, x1, y1 = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
    w, h = x1 - x0, y1 - y0
    side = max(w, h)
    left, top = (side - w) // 2, (side - h) // 2
    region = im.crop((x0, y0, x1, y1))
    centered = Image.new('RGB', (224, 224), 'white')
    centered.paste(region, ((224 - w) // 2, (224 - h) // 2))
    square = Image.new('RGB', (side, side), 'white')
    square.paste(region, (left, top))
    enlarged = square.resize((224, 224), Image.Resampling.BILINEAR)
    restored = enlarged.resize((side, side), Image.Resampling.BILINEAR).crop((left, top, left + w, top + h))
    roundtrip = im.copy()
    roundtrip.paste(restored, (x0, y0))
    assert np.array_equal(np.array(centered)[(224-h)//2:(224-h)//2+h, (224-w)//2:(224-w)//2+w], np.array(region))
    occupied = support.reshape(7, 32, 7, 32).any((1, 3)).sum()
    stats = [side / 224, w * h / (224 * 224), float(support.mean()), float(occupied),
             (((x0+x1)/2-112)**2 + ((y0+y1)/2-112)**2)**.5 / 224]
    return dict(native=im, recenter=centered, tight_square=enlarged, roundtrip=roundtrip), stats


class Images(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            values, stats = controls(im)
        mean = torch.tensor([.48145466, .4578275, .40821073])[:, None, None]
        std = torch.tensor([.26862954, .26130258, .27577711])[:, None, None]
        values = {name: (torch.from_numpy(np.array(im).copy()).permute(2, 0, 1).float()/255-mean)/std for name, im in values.items()}
        return values, torch.tensor(stats)
