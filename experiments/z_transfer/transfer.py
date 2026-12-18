"""Locked transfer of z. No per-query results, adaptation, or data-dependent settings."""
from pathlib import Path
import sys, json, hashlib, time, torch
from tf_sbir import data, metrics
from experiments.ext1_pair_replay import rgb_inference as api
from experiments.text_visual_fusion.evaluate import batched_metrics

ROOT=Path(__file__).resolve().parents[2]
INPUT=Path('/kaggle/input/datasets/b20dccn616nguynhutun')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Files:
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):return api.pixels(self.paths[i])

def inputs(split,lock):
    base='sketchy' if split=='sketchy_2' else 'tuberlin'
    root=INPUT/('sketchy/Sketchy' if base=='sketchy' else base)
    out={}
    for role in ('photo','sketch'):
        paths,_=data.collect_paths(root,sorted(data.UNSEEN_CLASSES[split]),role)
        paths=sorted(map(Path,paths))
        text='\n'.join('/kaggle/working/clip-rank/'+base+'/input/'+x.relative_to(root).as_posix() for x in paths)
        report=dict(count=len(paths),path_sha256=hashlib.sha256(text.encode()).hexdigest())
        print(split,role,report,flush=True)
        assert report==lock['coverage'][split][role]
        out[role]=paths
    return out

@torch.inference_mode()
def run(split):
    assert split in ('tuberlin','sketchy_2')
    destination=ROOT/'results'/('locked-z-'+split+'.json')
    assert not destination.exists()
    torch.manual_seed(42);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    start=time.monotonic();lock_path=Path(__file__).with_name('lock.json')
    lock=json.loads(lock_path.read_bytes())
    for f,h in lock['files'].items():assert sha(ROOT/f)==h,f
    paths=inputs(split,lock)
    ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    assert sha(ck)==lock['checkpoint']
    model=api.FrozenRGB(ck,'z');assert not any(p.requires_grad for p in model.visual.parameters())
    print('text ready',flush=True)
    G=torch.empty((len(paths['photo']),33121),device='cuda');chunks=[]
    for role in ('photo','sketch'):
        n=0
        for rgb in data.threaded_batches(Files(paths[role]),64,12,True):
            z=model(rgb,role)
            if role=='photo':G[n:n+len(rgb)]=z
            else:chunks.append((z@G.T).cpu())
            n+=len(rgb)
            if n%1024==0 or n==len(paths[role]):print(role,n,round(time.monotonic()-start),flush=True)
        assert n==len(paths[role])
    del G,model
    scores=torch.cat(chunks);del chunks
    assert scores.shape==(len(paths['sketch']),len(paths['photo']))
    assert torch.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1.00001
    names=sorted(data.UNSEEN_CLASSES[split])
    q,g=[torch.tensor([names.index(x.parent.name) for x in paths[k]]) for k in ('sketch','photo')]
    mk,pk=lock['cutoffs'][split];out=[];error=0.
    for i in range(0,len(q),64):
        a=scores[i:i+64];b=q[i:i+64]
        ref=metrics.evaluate_batch(list(zip(a,b,strict=True)),g,mk,pk)
        fast=batched_metrics(a,b,g,mk,pk)
        error=max(error,float((ref-fast).abs().max()));out.append(ref)
    assert error<1e-6,error
    avg=torch.cat(out).double().mean(0)
    result=dict(split=split,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                mAP=float(avg[0]),precision=float(avg[1]),map_k=mk,p_k=pk,max_error=error,
                queries=len(q),gallery=len(g),coverage=lock['coverage'][split],seconds=time.monotonic()-start,
                lock=sha(lock_path),code=sha(Path(__file__)),checkpoint=sha(ck))
    with destination.open('x') as f:json.dump(result,f,sort_keys=True)
    print('completed',split,sha(destination),flush=True)
if __name__=='__main__':run(sys.argv[1])
