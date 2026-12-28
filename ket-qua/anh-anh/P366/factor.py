"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
sd=t.jit.load(str(ck),map_location='cpu').state_dict();W=sd['visual.proj'].float().cuda();gamma=sd['visual.ln_post.weight'].float().cuda();del sd
U=T-T.mean(0);center=lambda z:z-z.mean(0,keepdim=True)
def rms(a):return a.square().mean().sqrt()
def gain(z):
 a=z.norm(dim=1);assert a.min()>1e-7;return a/rms(a)
G=center(gamma[:,None]*W);norm=gain(U@G.T);bare=gain(U@center(W).T);text=gain(U)
shuffle=norm[t.randperm(len(T),generator=t.Generator().manual_seed(42)).cuda()]
def infer(x):
 assert x.shape==(1,512)
 dd=90*(x.expand(23,-1).contiguous()@T.T)[0];v=dd-dd.mean();pull=v/norm
 temp=v*rms(pull-pull.mean())/rms(v)
 return t.stack([dd,pull,v/text,v/bare,v/shuffle,v*norm,temp]).softmax(1)
cutmix=t.arange(16,device='cuda')[:,None]; raw=[];ids=[]; start=time.time()
for i,x in enumerate(X):
 mat=infer(x[:1]);d=mat[5]-mat[0];gid=t.where(d>0,1,3);u=d.argmax();l=d.argmin();gid[u]=0;gid[l]=2; ids.append(t.stack([u,l]))
 mix=t.where(((cutmix>>gid)&1).bool(),mat[5],mat[0]);assert t.equal(mix[0],mat[0]) and t.equal(mix[-1],mat[5])
 score=(t.cat([mix,mix[:7]])@P.T).cpu()[:16];vals=[]
 for sc in [((score+1)*.5).clamp(t.finfo(t.float32).eps,1),score]:
  order=sc.topk(N,sorted=True).indices
  if k:
   top=sc.topk(200,sorted=True).indices;keep=t.ones_like(sc,dtype=t.bool);keep.scatter_(1,top,False);order=t.cat([top,order[keep.gather(1,order)].view(len(mix),-1)],1)
  rel=(g[order]==int(y[i])).float();ap=rel.cumsum(1)/t.arange(1,N+1).float()*rel
  vals.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1)for cut in (N,200)]).numpy())
 raw.append(vals)
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p366.npz',scores=raw,ids=t.stack(ids).cpu().numpy(),y=y);print('done',time.time()-start,flush=True)
