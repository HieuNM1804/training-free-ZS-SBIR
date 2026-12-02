"""Encode each sketch once; no image variants, gallery adaptation or training."""
from pathlib import Path
import hashlib,json,torch
from torch.utils.data import DataLoader
from native_clip import build_model
from image_data import Images
from readout import CorrelativeReadout
P=Path('/kaggle/working/clip-rank')

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def encode(split,coverage,expected):
    root=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    classes=set(json.loads((P/'sketchy/classes.json').read_text())[split]);paths=[]
    for shard in range(4):
        names,_,extra=torch.load(root/f'tu-sketch-{shard}.pt',weights_only=True)
        assert extra is None
        paths.extend(p for p in names if Path(p).parent.name in classes)
    assert len(paths)==coverage['sketch']['count']
    assert hashlib.sha256('\n'.join(paths).encode()).hexdigest()==coverage['sketch']['path_sha256']
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    assert digest(model)==expected
    reader=CorrelativeReadout(model);features={};statistics={};first=None
    for pixels in DataLoader(Images(paths),batch_size=128,num_workers=2,shuffle=False):
        pixels=pixels.cuda()
        outputs,stats=reader(pixels)
        if first is None:
            first={n:v[:3].clone() for n,v in outputs.items()}
            for i in range(3):
                single,_=reader(pixels[i:i+1])
                for name in outputs:assert torch.allclose(first[name][i],single[name][0],atol=2e-6,rtol=2e-5)
        for name,value in outputs.items():features.setdefault(name,[]).append(value.cpu())
        for name,value in stats.items():statistics.setdefault(name,[]).append(value.cpu())
    reader.close();assert digest(model)==expected
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    return {n:torch.cat(v) for n,v in features.items()},{n:torch.cat(v) for n,v in statistics.items()}
