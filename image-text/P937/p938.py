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
        f=sets[int(MODE.endswith('random'))];l=p*f;c=l.sum(-1,True)
        if MODE.startswith('full'):
            h=p*(~f & ~eye);d=h.sum(-1,True);u=t.where(d>1e-12,c,0.)
            p.add_(u*(h/d.clamp_min(1e-12)-l/c.clamp_min(1e-12)))
        else:
            h=a[:,1:,:].clone();h[:,:,1:]-=l;d=h.sum(-1,True);u=t.where(d>1e-12,u,0.)
            a[:,1:,:].add_(u*h/d.clamp_min(1e-12));p.sub_(u*l/c.clamp_min(1e-12))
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
  idx=meta['idx'];a=np.memmap('log938'+MODE+'.bin',mode='w+',shape=(len(idx),D),dtype='<f4')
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
  for MODE in ['fullparity','fullrandom','smallparity','smallrandom']:
   u=evaluate();zz.append(u[:,:32875]);logs.append(u[:,32875:]);duration.append(time.perf_counter()-start);print(MODE,flush=True)
  t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
  k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
  def load(key):
   p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
  T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
  def post(x):return (90*(x@T.T)).softmax(-1)
  L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
  def evaluate(s,target):
   assert s.isfinite().all() and s.abs().max()<1.0001
   top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
   return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

  sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
  cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)
  V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
  for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])


  ref=np.load('p937.npz');assert np.array_equal(ref['idx'],idx) and np.array_equal(ref['y'],y)
  A=[];chk=[];top=[];a=zz
  for i,x in enumerate(Q):
   q=t.from_numpy(x).view(6,512).cuda();z=t.from_numpy(np.stack([v[i] for v in a])).cuda();s=t.cat([post(q)@H.T,(90*z).softmax(1)@H.T],0).cpu();d=evaluate(s,int(y[i]));A.append(d.numpy());ids=((1+s)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices[:,:200];top.append((labs[ids]==int(y[i])).sum(1).numpy())
   if i in (0,len(y)-1):
    kd=metrics.evaluate_batch([(row,int(y[i]))for row in s],labs,200 if k else 0,200 if k else 100);chk.append(float(abs(d[0]-kd[:,0]).max()))
  assert max(chk)<2e-5
  m=np.stack(logs).reshape(4,len(y),11,5);assert m[...,3].min()>-1e-6 and m[...,4].max()<2e-5
  np.savez_compressed('p938.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p937.npz'),cache=str(cap['sha']),A=A,hits=top,err=chk,m=m,duration=duration,total=time.perf_counter()-start,mem=t.cuda.max_memory_allocated(),gpu=t.cuda.get_device_name(),torch=str(t.__version__));print('done')
