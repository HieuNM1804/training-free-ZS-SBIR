"""Deterministic rendered public vocabulary; no downloaded resources."""
import hashlib,random
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont

def font_path():
    path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if not path.is_file():
        from matplotlib.font_manager import findfont,FontProperties
        path=Path(findfont(FontProperties(family='DejaVu Sans'),fallback_to_default=False))
    assert path.is_file()
    return path

def rendered_bank(words,permuted=False):
    path=font_path();images=[];hashes=[];unchanged=[]
    for i,word in enumerate(words):
        text=word
        if permuted:
            rng=random.Random(42+i);parts=[]
            for token in word.split(' '):
                letters=list(token);rng.shuffle(letters);parts.append(''.join(letters))
            text=' '.join(parts)
            if text==word:unchanged.append(i)
        im=Image.new('RGB',(224,224),'white');draw=ImageDraw.Draw(im)
        for size in range(40,3,-1):
            font=ImageFont.truetype(str(path),size);box=draw.textbbox((0,0),text,font=font)
            if box[2]-box[0]<=200 and box[3]-box[1]<=200:break
        assert box[2]-box[0]<=200
        xy=((224-box[2]+box[0])/2-box[0],(224-box[3]+box[1])/2-box[1])
        draw.text(xy,text,font=font,fill='black')
        raw=np.asarray(im).copy();hashes.append(hashlib.sha256(raw.tobytes()).hexdigest())
        z=torch.from_numpy(raw).permute(2,0,1).float()/255
        z=(z-torch.tensor([.48145466,.4578275,.40821073])[:,None,None])/torch.tensor([.26862954,.26130258,.27577711])[:,None,None]
        images.append(z)
    return torch.stack(images),dict(font_path=str(path),font_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),image_sha256=hashes,unchanged_permutations=unchanged)
