"""Deterministic word panels rendered only on Kaggle."""
import hashlib,random
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import interpolate
from PIL import Image,ImageDraw,ImageFont

def panels(words,permuted=False):
    from matplotlib.font_manager import findfont,FontProperties
    fontpath=Path(findfont(FontProperties(family='DejaVu Sans'),fallback_to_default=False))
    images=[];hashes=[];unchanged=[]
    for i,word in enumerate(words):
        text=word
        if permuted:
            rng=random.Random(42+i);parts=[]
            for token in word.split():
                chars=list(token);rng.shuffle(chars);parts.append(''.join(chars))
            text=' '.join(parts)
            if text==word:unchanged.append(i)
        im=Image.new('RGB',(224,32),'white');draw=ImageDraw.Draw(im)
        for size in range(24,3,-1):
            font=ImageFont.truetype(str(fontpath),size);b=draw.textbbox((0,0),text,font=font)
            if b[2]-b[0]<=208 and b[3]-b[1]<=28:break
        draw.text(((224-b[2]+b[0])/2-b[0],(32-b[3]+b[1])/2-b[1]),text,font=font,fill='black')
        raw=np.asarray(im).copy();hashes.append(hashlib.sha256(raw.tobytes()).hexdigest())
        images.append(torch.from_numpy(raw).permute(2,0,1).float()/255)
    return torch.stack(images),dict(font_sha256=hashlib.sha256(fontpath.read_bytes()).hexdigest(),strip_sha256=hashes,unchanged_permutations=unchanged)

def normalize_pixels(x):
    mean=x.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
    std=x.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
    return (x-mean)/std

def frame(normalized):
    mean=normalized.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
    std=normalized.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
    raw=normalized*std+mean
    canvas=raw.new_ones(len(raw),3,224,224)
    canvas[:,:,:192,16:208]=interpolate(raw,size=(192,192),mode='bilinear',align_corners=False,antialias=True)
    return canvas

def combine(canvas,strips):
    b,k=strips.shape[:2]
    out=canvas[:,None].expand(-1,k,-1,-1,-1).clone()
    out[:,:,:,-32:,:]=strips
    return normalize_pixels(out.reshape(b*k,3,224,224))
