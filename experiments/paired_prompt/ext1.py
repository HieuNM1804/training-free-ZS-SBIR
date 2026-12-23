"""Frozen CLIP, no gradient. Evaluation only uses labels once descriptors have been computed."""
from pathlib import Path
import json,sys,time,hashlib
import torch as t
from torch.nn.functional import normalize
from experiments.z_transfer.transfer import Files,inputs,sha,data,metrics,batched_metrics
from experiments.ext1_pair_replay.role_zsingle import text_bank
from baselines.text601_k8_sum.native_clip import build_model
from .pooling import prepare,neighbors
from .vote import votes,orient,matrix
ROOT=Path(__file__).resolve().parents[2]
@t.inference_mode()
def run(split,expected):
    start=time.monotonic();file=Path(__file__).with_name('vote-lock.json');assert sha(file)==expected
    lock=json.loads(file.read_bytes());assert split in ('sketchy_1',)
    for k,h in lock['files'].items():assert sha(ROOT/k)==h,k
    dest=ROOT/'results'/('vote23_'+split+'.json');assert not dest.exists()
    t.manual_seed(42);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
    paths=ext1_paths();lock['coverage'][split]=COVER;lock['cutoffs'][split]=(0,100);ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert sha(ck)==lock['checkpoint']
    clip=build_model(t.jit.load(str(ck),map_location='cpu').state_dict()).float().eval().requires_grad_(False).cuda()
    mean,std=[t.tensor(v,device='cuda')[:,None,None] for v in [data.CLIP_MEAN,data.CLIP_STD]]
    T=text_bank(clip);print('bank',T.shape,flush=True)
    def encode(role):
        result=[]
        for i,b in enumerate(data.threaded_batches(Files(paths[role]),64,12,True)):
            v=b.cuda().permute(0,3,1,2).contiguous().float()/255
            result.append(normalize(clip.encode_image((v-mean)/std).float(),dim=1))
            if i%64==0:print(role,i,round(time.monotonic()-start),flush=True)
        return t.cat(result)
    q,g=encode('sketch'),encode('photo');del clip
    mk,pk=lock['cutoffs'][split];all_rows=[];err=0.
    Q,G=prepare(q,g,T,'Z')
    seed=t.cat([batch@G.T for batch in Q.split(64)])
    del Q,G
    W=matrix(neighbors(g,256))
    for mode in lock['modes']:
        if mode=='Z': scores=seed.cpu()
        else:
            A=orient(W,mode)
            scores=t.cat([(next(votes(b,A))/1.50001).cpu() for b in seed.split(64)])
            del A
        assert scores.isfinite().all() and scores.min()>=0 and scores.max()<1.0001
        names=sorted(data.UNSEEN_CLASSES[split]);y,l=[t.tensor([names.index(x.parent.name) for x in paths[k]]) for k in ('sketch','photo')]
        rows=[]
        for i,a in enumerate(scores.split(64)):
            b=y[64*i:64*i+len(a)]
            ref=metrics.evaluate_batch(list(zip(a,b,strict=True)),l,mk,pk);fast=batched_metrics(a,b,l,mk,pk)
            err=max(err,float((ref-fast).abs().max()));rows.append(ref)
        assert err<1.e-6;del scores
        all_rows.append(t.cat(rows).double());print('evaluated',mode,round(time.monotonic()-start),flush=True)
    values=t.stack(all_rows);assert len(names)==25
    counts=t.bincount(y);draw=t.randint(len(names),(5000,len(names)),generator=t.Generator().manual_seed(42))
    def diff(i,j):
        v=values[i,:,0]-values[j,:,0];s=t.zeros(len(names),dtype=t.double).scatter_add_(0,y,v)
        return [v.mean().item(),*t.quantile(s[draw].sum(1)/counts[draw].sum(1),t.tensor([.025,.975],dtype=t.double)).tolist(),int((s>0).sum())]
    result=dict(lock=expected,split=split,seed=42,coverage=lock['coverage'][split],modes=lock['modes'],scores=values.mean(1).tolist(),deltas=[diff(1,i) for i in range(len(values))],seconds=time.monotonic()-start,max_error=err,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),version=str(t.__version__))
    with dest.open('x') as f:json.dump(result,f,sort_keys=True)
    print('done',sha(dest),flush=True)
COVER={}
def ext1_paths():
    import hashlib
    from experiments.z_transfer.transfer import INPUT
    root=INPUT/'sketchy/Sketchy';out={}
    for role,n,h in [('sketch',14179,'ca726b9f1c001f13af5c58035cf7b1ec996f15cae2b38f7007a4c892c5115576'),('photo',17100,'a8bfe6933994e7b704d35af7386959246d271f5cc21db81676f0bb7d93548c2a')]:
        paths,_=data.collect_paths(root,sorted(data.UNSEEN_CLASSES['sketchy_1']),role)
        out[role]=sorted(map(Path,paths))
        rows=['/kaggle/working/clip-rank/sketchy/input/'+x.relative_to(root).as_posix() for x in out[role]]
        assert len(rows)==n and hashlib.sha256(chr(10).join(rows).encode()).hexdigest()==h
        COVER[role]=dict(count=n,path_sha256=h)
    return out
if __name__=='__main__':run(*sys.argv[1:])
