"""Original-image CLIP caches: two workers, four shards, no augmentation."""
from pathlib import Path
import hashlib, json, sys, time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P = Path('/kaggle/working/clip-rank')
sys.path[:0] = [str(P/'residual-evidence-audit'), str(P/'register-mechanism-audit')]
from native_clip import build_model
from dataset import Images
EXPECTED = '0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'

def digest(model):
    h = hashlib.sha256()
    for p in model.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def run(dataset, worker):
    assert dataset in ['sketchy','tuberlin'] and worker in [0,1]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = '/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
    jit = torch.jit.load(ck, map_location='cpu')
    model = build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
    del jit
    assert digest(model) == EXPECTED
    classes = json.loads((P/'sketchy/classes.json').read_text())
    names = sorted(set(classes['sketchy_1']+classes['sketchy_2'])) if dataset=='sketchy' else sorted(classes['tuberlin'])
    rows = []
    start = time.time()
    for role in ['photo','sketch']:
        paths = sorted(str(f) for c in names for f in (P/dataset/'input'/role/c).iterdir() if f.is_file())
        for shard in [worker,worker+2]:
            chosen = paths[len(paths)*shard//4:len(paths)*(shard+1)//4]
            assert chosen
            loader = DataLoader(Images(chosen),batch_size=128,num_workers=2,pin_memory=True,shuffle=False)
            encoded = [normalize(model.encode_image(x.cuda(non_blocking=True)).float(),dim=1).cpu() for x in loader]
            features = torch.cat(encoded)
            assert features.shape == (len(chosen),512) and torch.isfinite(features).all()
            target = P/dataset/f'tu-{role}-{shard}.pt'
            temp = target.with_suffix('.tmp')
            torch.save((chosen,features,None),temp);temp.replace(target)
            rows.append(dict(role=role,shard=shard,count=len(chosen),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            print('SAVED',dataset,role,shard,len(chosen),flush=True)
    assert digest(model)==EXPECTED and all(p.grad is None and not p.requires_grad for p in model.parameters())
    result=dict(dataset=dataset,worker=worker,rows=rows,checkpoint=EXPECTED,augmentation=False,gradients=False,training=False,seconds=time.time()-start)
    (P/dataset/f'original-worker-{worker}.json').write_text(json.dumps(result,indent=2))
    print('COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
