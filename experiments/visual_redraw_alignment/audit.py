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
 for i in range(11):seq=v.transformer.resblocks[i](seq)
 z=b.ln_1(seq)[1:].transpose(0,1)
 a=F.linear(z,bank).transpose(1,2).softmax(-1)
 val=F.linear(z,wv).reshape(len(z),49,12,64).transpose(1,2)
 u=read((a.unsqueeze(-2)@val).squeeze(-2))
 return u,a,val

flat=[]
for batch in data.threaded_batches(Photos(photos),64,8,False):
 raw=t.from_numpy(np.asarray(batch,dtype=np.uint8).reshape(-1,224,224,3).copy());n=len(raw)
 if n<64:raw=t.cat([raw,raw[:1].expand(64-n,-1,-1,-1)])
 flat.append(F.normalize(trace(raw)[0],dim=1)[:n])
P=t.cat(flat);assert len(P)==G
print('indexed',len(P),flush=True)
C=t.stack([P[gallery==c].double().mean(0)for c in range(25)]);D=(C-C.mean(0))*25/24
out=np.zeros((25,2,2,7));err=maxid=0
P=P.double();W=center(att.out_proj.weight.T.double())*v.ln_post.weight.double();W=W@v.proj.double()
def calc(uu,aa,zz,d):
 e=(zz[0].double()@(W@d).view(12,64,1)).squeeze(-1)
 x=center(e);q=center(aa[0].double());S=x.norm(dim=-1);B=q.norm(dim=-1)
 return (uu.double()[0]@d,1/uu.double().norm(),e.mean(-1),S,B,(x*q).sum(-1)/(S*B).clamp_min(1e-40))
def shap(x,y):
 a,b,m,*v=x;A,B,M,*V=y
 def part(i):
  j,k=(i+1)%3,(i+2)%3
  return (V[i]-v[i])*(2*v[j]*v[k]+V[j]*v[k]+v[j]*V[k]+2*V[j]*V[k])/6
 return t.stack([A*B-a*b,(B-b)*(a+A)/2,*[r.sum()*(B+b)/2 for r in [M-m,part(0),part(1),part(2)]]])
for num,(g,ids)in enumerate(source.items()):
 logs=[]
 for ix in ids:
  u,a,z=trace(t.from_numpy(pixels(paths[ix]))[None]);sc=(P.float()*F.normalize(u,dim=1)).sum(1).cpu().numpy()
  maxid=max(maxid,float(abs(sc-row(ix)[2]).max()));assert maxid<2e-5
  logs.append((u,a,z))
 if len(ids)<2:continue
 c=gallery[g];rel=gallery==c
 for ix,i in enumerate(ids):
  kd=((t.tensor(row(i)[2])+1)*.5).clamp(t.finfo(t.float32).eps,1.)
  o=kd.topk(G).indices.numpy();r=np.where(rel[o])[0]+1;R=len(r);n=r-np.arange(1,R+1);nz=n>0;p=o[r[nz]-1];neg=o[~rel[o]]
  for a in (0,1):
   m=neg[np.random.default_rng([42+a,i,2]).integers(n[nz])];w=n[nz]/(R*r[nz])*(kd[p]<kd[m]).numpy()
   j=int(np.random.default_rng([42+a,i,2,167]).choice([k for k in ids if k!=i]))
   for band,wt in enumerate((w,w*(r[nz]>1000))):
    if not wt.sum():continue
    t0=t.tensor(wt,device='cuda');d=(C[c]*R*t0.sum()-t0@P[p])/(R-1)-((C.sum(0)-C[c])*t0.sum()-t0@C[gallery[m]])/23
    res=shap(calc(*logs[ix],d),calc(*logs[ids.index(j)],d)).cpu().numpy()
    de=row(j)[2].astype(float)-row(i)[2];cm=np.bincount(gallery,weights=de)/np.bincount(gallery)
    ref=wt@((cm[c]*R-de[p])/(R-1)-(cm.sum()-cm[c]-cm[gallery[m]])/23)
    err=max(err,abs(res[0]-ref),abs(res[1:].sum()-ref));assert err<2e-5, (i,res,ref)
    out[c,a,band]+=np.r_[wt.sum(),res]
 if num%200==0:print('source',num,err,maxid,flush=True)
np.savez_compressed(Path(__file__).with_name('agg.npz'),data=out,n=cnt,ap=ap.mean(0),max_error=np.array([err,maxid]));print('complete',err,maxid,flush=True)
