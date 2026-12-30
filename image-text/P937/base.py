from pathlib import Path
import sys, numpy as np,torch as t,hashlib,json,subprocess as sp,time
from experiments.one_sketch.worker import receive,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD
from torch.nn import functional as F
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
def encode(v,rgb,T):
    assert len(rgb)==1
    x=v.conv1(rgb).flatten(2).transpose(1,2)[0]
    x=t.cat([v.class_embedding[None],x])+v.positional_embedding
    g=t.arange(49,device=x.device)%2
    r=g[t.randperm(49,generator=t.Generator().manual_seed(42))]
    sets=[g[None]!=g[:,None],r[None]!=r[:,None]];eye=t.eye(49,dtype=t.bool,device=x.device)
    seq=v.ln_pre(x)[:,None];blocks=v.transformer.resblocks;log=[]
    for b in blocks[:11]:
        att=b.attn;z=b.ln_1(seq);q,k,v0=F.linear(z,att.in_proj_weight,att.in_proj_bias).view(50,3,12,64).permute(1,2,0,3)
        a=(q@k.transpose(-1,-2)/8).softmax(-1);p=a[:,1:,1:];m,n=[(p*mask).sum(-1,True)for mask in sets];u=t.minimum(m,n)
        if MODE!='dd':
            f=sets[int(MODE=='random')];l=p*f;h=p*(~f & ~eye);c=l.sum(-1,True);d=h.sum(-1,True);u=t.where(d>1e-12,u,0.)
            p.add_(u*(h/d.clamp_min(1e-12)-l/c.clamp_min(1e-12)))
        log.extend([m.mean(),n.mean(),u.mean(),a.min(),abs(a.sum(-1)-1).max()]);seq=seq+att.out_proj((a@v0).transpose(0,1).reshape(50,1,768));seq=seq+b.mlp(b.ln_2(seq))
    b=blocks[11];norm=b.ln_1(seq);init=v.ln_pre(x[:1]);att=b.attn
    y=att(b.ln_1(init)[:,None],norm[1:],norm[1:],attn_mask=None,need_weights=False)[0]+seq[:1]
    out=v.ln_post(y+b.mlp(b.ln_2(y)))[:,0]@v.proj
    return t.cat([F.normalize(out,dim=1)@T.T,t.stack(log)[None]],1)
D=32875+55
@t.inference_mode()
def worker():
 from pathlib import Path
 import numpy as np, torch as t, sys, hashlib,json,time
 from torch.nn.functional import normalize
 from experiments.one_sketch.visual import Transformer,LayerNorm
 from experiments.one_sketch.worker import CHECKPOINT_SHA,restrict
 from tf_sbir import metrics
 t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
 k=int(sys.argv[1]);root=Path(__file__).resolve().parent;N=int(sys.argv[3])


 ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 assert hashfile(ck)==CHECKPOINT_SHA;w=t.jit.load(str(ck),map_location='cpu').state_dict()
 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 del w
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
 def read(x):return encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,T)
 read(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,guard=restrict())),flush=True)
 while sys.stdin.buffer.read(1):
  sys.stdout.buffer.write(read(receive(PIXELS)).cpu().numpy().tobytes());sys.stdout.buffer.flush()
@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels,Photos
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N),MODE],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==meta['model']
  idx=meta['idx'];a=np.memmap('log937'+MODE+'.bin',mode='w+',shape=(len(idx),D),dtype='<f4')
  for j,t0 in enumerate(idx):
   w.stdin.write(b'1'+pixels(paths[t0]).tobytes());w.stdin.flush();a[j]=np.frombuffer(w.stdout.read(4*D),'<f4')
  w.stdin.close();assert w.wait(timeout=45)==0
 a.flush();assert np.isfinite(a).all();return a

if __name__=='__main__':
 if len(sys.argv)>2:
  MODE=sys.argv[4];worker()
 else:
  sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
  start=time.perf_counter();zz=[];logs=[];duration=[]
  for MODE in ['dd','parity','random']:
   u=evaluate();zz.append(u[:,:32875]);logs.append(u[:,32875:]);duration.append(time.perf_counter()-start);print(MODE,flush=True)
