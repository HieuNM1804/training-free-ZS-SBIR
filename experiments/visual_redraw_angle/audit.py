"""Kaggle only. Analyze scores already committed by the evaluator. No score changes."""
from pathlib import Path
import json,numpy as np,hashlib,torch
from experiments.one_sketch.evaluate import ext1_paths,data
from experiments.one_sketch.path_pairs import links
sha=lambda b:hashlib.sha256(b).hexdigest()
root=Path('/kaggle/working/visual166');N=14179;G=17100
names=sorted(data.UNSEEN_CLASSES['sketchy_1']);photos,paths=ext1_paths(names,True)
classes=np.array([names.index(p.parent.name)for p in paths]);src=np.array(links(photos,paths));gallery=np.array([names.index(p.parent.name)for p in photos]);assert (classes==gallery[src]).all()
files=[];ap=np.empty((N,4));hashes=[]
for gpu in (0,1):
 d=root/str(gpu)/'image';p=d/'scored166.f32';m=len(paths[gpu::2]);assert p.stat().st_size==4*4*m*G
 M=np.memmap(p,dtype=np.float32,mode='r',shape=(m,4,G));files.append(M)
 with np.load(d/'full/paired.npz')as z:
  v=z['path_data'];assert v.shape==(m,4,32);np.testing.assert_array_equal(classes[gpu::2],z['class_ids']);assert z['modes'][[0,21,1,4]].tolist()==['CLIP','NP','FP','Psham'];ap[gpu::2]=z['ap_all'][:,[0,21,1,4]]
  for i in range(m):
   for k in range(4):assert sha(M[i,k].tobytes())==v[i,k].tobytes().hex()
  hashes.append(sha(v.tobytes()))
print('verified',N,hashes,flush=True)
means=np.zeros((25,4,G));source={}
def row(i):return files[i%2][i//2]
for i,(c,s) in enumerate(zip(classes,src)):
 means[c]+=row(i);source.setdefault(s,[]).append(i)
cnt=np.bincount(classes);means/=cnt[:,None,None];total=means.sum(0)
assert len(source)==2500 and np.isfinite(means).all()
from experiments.one_sketch.worker import VisionTransformer,CHECKPOINT_SHA,CLIP_MEAN,CLIP_STD
from pathlib import Path
import torch as t, torch.nn.functional as F,json,hashlib
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))

t.set_num_threads(1);t.manual_seed(42);t.set_grad_enabled(False)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert hashlib.sha256(ck.read_bytes()).hexdigest()==CHECKPOINT_SHA
v=VisionTransformer(224,32,768,12,12,512)
v.load_state_dict({k[7:]:x for k,x in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')},strict=True)
v=v.float().eval().requires_grad_(False)
from experiments.one_sketch.evaluate import pixels,Photos
from experiments.one_sketch.paths import center
v.cuda();t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
b=v.transformer.resblocks[-1];att=b.attn
wq,wk,wv=att.in_proj_weight.chunk(3);bq=att.in_proj_bias[:768]
init=v.ln_pre(v.class_embedding+v.positional_embedding[0]);q0=F.linear(b.ln_1(init),wq,bq).reshape(12,64)
bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
def read(z):return (center(F.linear(z.flatten(-2),att.out_proj.weight))*v.ln_post.weight)@v.proj
def trace(raw):
 x=(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std
 seq=v.conv1(x).flatten(2).transpose(1,2)
 seq=v.ln_pre(t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)+v.positional_embedding).permute(1,0,2)
 for i in range(9):seq=v.transformer.resblocks[i](seq)
 out=[]
 for ii in (9,10):
  blk=v.transformer.resblocks[ii]
  mid=seq+blk.attention(blk.ln_1(seq));seq=mid+blk.mlp(blk.ln_2(mid))
  for state in (mid,seq):
   z=b.ln_1(state)[1:].transpose(0,1)
   a=F.linear(z,bank).transpose(1,2).softmax(-1)
   val=F.linear(z,wv).reshape(len(z),49,12,64).transpose(1,2)
   out.append(F.normalize(read((a.unsqueeze(-2)@val).squeeze(-2)),dim=1))
 return t.stack(out,1)
flat=[]
for batch in data.threaded_batches(Photos(photos),64,8,False):
 raw=t.from_numpy(np.asarray(batch,dtype=np.uint8).reshape(-1,224,224,3).copy());n=len(raw)
 if n<64:raw=t.cat([raw,raw[:1].expand(64-n,-1,-1,-1)])
 flat.append(trace(raw)[:n])
P=t.cat(flat);del flat
assert P.shape==(G,4,512);print('indexed',len(P),flush=True)
S=t.stack([P[gallery==c].sum(0,dtype=t.float64)for c in range(25)]).cpu().numpy();T=S.sum(0)
R=np.bincount(gallery);A=np.zeros((25,2,2,12));num=np.zeros((25,2,2),int);err=np.zeros(3)
def dot(x,y):return np.sum(x*y,axis=-1)
def norm(x):return np.linalg.norm(x,axis=-1)
def decomp(x,y):
 X=norm(x);Y=norm(y);q=x/X[:,:,None];p=y/Y[:,:,None];C=dot(q,p)
 a,b,c=[z[:,::2]for z in (X,Y,C)];d,e,f=[z[:,1::2] for z in (X,Y,C)]
 def w(v,r,V,R):return (2*v*r+v*R+V*r+2*V*R)/6
 W=w(a,b,d,e);ang=(f-c)*W
 Q=dot(q[:,1::2],p[:,::2]);H=dot(q[:,::2],p[:,1::2]);sq=.5*(Q-c+f-H)*W
 U=(d-a)*w(b,c,e,f);V=(e-b)*w(a,c,d,f)
 M=a*b*c;N1=d*e*f
 vals=np.stack([M,N1,U,V,ang,sq,ang-sq,(Q-c)*W,(H-c)*W,(f-H)*W,(f-Q)*W,W*(f-Q-H+c)],-1)
 assert np.isfinite(vals).all();err[2]=max(err[2],abs(N1-M-U-V-ang).max())
 return vals.mean(0)
for ix,(g,ids) in enumerate(source.items()):
 c=gallery[g];assert all(classes[u]==c for u in ids)
 rel=gallery==c;Y=(S[c]-P[g].double().cpu().numpy())/(R[c]-1)-(T-S[c])/(G-R[c])
 probe=[];alt=[]
 for i in ids:
  vec=trace(t.from_numpy(pixels(paths[i]))[None])[0]
  sc=(P[:,3]*vec[3]).sum(1).cpu().numpy();err[0]=max(err[0],float(abs(sc-row(i)[2]).max()))
  probe.append(vec.double().cpu().numpy());tmp=[]
  for k in (3,0):
   kd=((t.tensor(row(i)[k])+1)*.5).clamp(t.finfo(t.float32).eps,1.)
   o=kd.topk(G,sorted=True).indices.numpy();r=np.where(rel[o])[0]+1;pr=np.arange(1,len(r)+1)/r
   err[1]=max(err[1],abs(pr.mean()-ap[i,k]));tmp.append(pr[o[r-1]!=g].mean())
  alt.append(tmp)
 assert err.max()<2e-5,err
 for kk,t0 in enumerate(np.array(alt).T):
  lo,hi=np.where(t0[None]-t0[:,None]>=.30)
  if len(lo):
   delta=np.array(probe)[hi]-np.array(probe)[lo]
   A[c,kk]+=decomp(delta,np.broadcast_to(Y,delta.shape));num[c,kk]+=[1,len(lo)]
 if ix%200==0:print('source',ix,err,flush=True)
print(num.sum(0),flush=True)
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=A,n=num,max_error=err);print('complete',err,flush=True)
