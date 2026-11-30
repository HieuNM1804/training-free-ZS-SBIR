"""Rebuild frozen CLIP caches on the attached offline Kaggle runtime only."""
from pathlib import Path
import sys, json, time, hashlib, platform
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

P=Path('/kaggle/working/clip-rank')
CK=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
sys.path[:0]=[str(P/'residual-evidence-audit'),str(P/'register-mechanism-audit'),str(P/'runtime-recovery')]
from native_clip import build_model
from dataset import Images
from prompts import OfflineTokenizer

def parameter_hash(model):
    h=hashlib.sha256()
    for p in model.parameters(): h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.inference_mode()
def main(worker):
    assert P.is_dir() and CK.is_file()
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    start=time.time()
    jit=torch.jit.load(str(CK),map_location='cpu')
    model=build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
    del jit
    before=parameter_hash(model)
    classes=json.loads((P/'sketchy/classes.json').read_text())
    union=sorted(set(classes['sketchy_1']+classes['sketchy_2']))
    rows=[]
    if worker==0:
        words=json.loads((P/'words.json').read_text());tokenizer=OfflineTokenizer(P)
        for name,template in [('drawing','a drawing of a {}.'),('photo','a photo of the {}.')]:
            tokens=tokenizer([template.format(w) for w in words]).cuda()
            features=torch.cat([normalize(model.encode_text(b).float(),dim=1).cpu() for b in tokens.split(128)])
            torch.save(features,P/(name+'.pt'))
        print('WORD_BANKS_READY',flush=True)
    for role in ('photo','sketch'):
        paths=sorted(str(f) for c in union for f in (P/'sketchy/input'/role/c).iterdir() if f.is_file())
        counts={s:sum(Path(f).parent.name in classes[s] for f in paths) for s in ('sketchy_1','sketchy_2')}
        expected={'photo':{'sketchy_1':17100,'sketchy_2':12552},'sketch':{'sketchy_1':14179,'sketchy_2':12694}}
        assert counts==expected[role],(role,counts)
        for shard in (worker,worker+2):
            lo=len(paths)*shard//4;hi=len(paths)*(shard+1)//4
            selected=paths[lo:hi];original=[];flipped=[]
            loader=DataLoader(Images(selected),batch_size=128,num_workers=2,pin_memory=True,shuffle=False)
            for step,pixels in enumerate(loader):
                pixels=pixels.cuda(non_blocking=True)
                original.append(normalize(model.encode_image(pixels).float(),dim=1).cpu())
                if role=='sketch':flipped.append(normalize(model.encode_image(pixels.flip(-1)).float(),dim=1).cpu())
                if step%25==0:print(role,shard,step,len(loader),round(time.time()-start,1),flush=True)
            output=P/'sketchy'/f'tu-{role}-{shard}.pt'
            torch.save((selected,torch.cat(original),torch.cat(flipped) if flipped else None),output)
            rows.append(dict(role=role,shard=shard,count=len(selected),source_counts=counts,
                ordered_path_sha256=hashlib.sha256('\n'.join(selected).encode()).hexdigest(),
                cache_sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
            print('SAVED',output.name,len(selected),round(time.time()-start,1),flush=True)
    after=parameter_hash(model)
    assert before==after and not torch.is_grad_enabled()
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    report=dict(worker=worker,torch=torch.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(),
                seconds=time.time()-start,rows=rows,parameters_before=before,parameters_after=after,
                dtype='float32',tf32=False,training=False,gradients=False,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (P/'runtime-recovery'/f'worker-{worker}.json').write_text(json.dumps(report,indent=2))
    print('DONE',json.dumps(report),flush=True)

if __name__=='__main__':main(int(sys.argv[1]))
