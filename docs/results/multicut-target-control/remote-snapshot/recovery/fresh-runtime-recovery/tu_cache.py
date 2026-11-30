"""Restore frozen TU-Berlin features on an assigned Kaggle GPU."""
from pathlib import Path
import sys,json,time,hashlib
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'tuberlin'
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit')]
from native_clip import build_model
from dataset import Images

def digest(model):
    h=hashlib.sha256()
    for p in model.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(worker):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())['tuberlin']
    jit=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False);del jit
    before=digest(model);rows=[]
    for role in ('photo','sketch'):
        paths=sorted(str(f) for c in classes for f in (O/'input'/role/c).iterdir() if f.is_file())
        for shard in (worker,worker+2):
            selected=paths[len(paths)*shard//4:len(paths)*(shard+1)//4];original=[];flipped=[]
            loader=DataLoader(Images(selected),batch_size=128,num_workers=2,pin_memory=True,shuffle=False)
            for step,pixels in enumerate(loader):
                pixels=pixels.cuda(non_blocking=True);original.append(normalize(model.encode_image(pixels).float(),dim=1).cpu())
                if role=='sketch':flipped.append(normalize(model.encode_image(pixels.flip(-1)).float(),dim=1).cpu())
                if step%25==0:print(role,shard,step,len(loader),flush=True)
            output=O/f'tu-{role}-{shard}.pt'
            torch.save((selected,torch.cat(original),torch.cat(flipped) if flipped else None),output)
            rows.append(dict(role=role,shard=shard,count=len(selected),cache_sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
    after=digest(model);assert before==after and all(not p.requires_grad and p.grad is None for p in model.parameters())
    out=dict(worker=worker,rows=rows,seconds=time.time()-start,parameters_before=before,parameters_after=after,gradients=False,training=False)
    (O/f'worker-{worker}.json').write_text(json.dumps(out,indent=2));print('DONE',json.dumps(out),flush=True)

if __name__=='__main__':main(int(sys.argv[1]))
