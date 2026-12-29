import hashlib,json,numpy as np,torch as t,sys
from torch.nn import functional as F
from pathlib import Path
from experiments.one_sketch.visual import VisionTransformer
t.set_num_threads(1);t.manual_seed(42);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);I=np.arange(k,83,2);m=json.loads(Path('cache.json').read_text());ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert hashlib.sha256(ck.read_bytes()).hexdigest()==m['sha']
w=t.jit.load(str(ck),map_location='cpu').state_dict();V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({n[7:]:x for n,x in w.items() if n.startswith('visual.')});V=V.eval().requires_grad_(False).float().cuda();del w
def load(s):
 p=Path(s+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==m[s][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,2,50,768)).cuda()
L=t.arange(49,device='cuda');u=t.cat([L[L%7<6],L[:42]]);v=t.cat([L[L%7<6]+1,L[:42]+7]);perm=t.randperm(49,device='cuda');checks=[]
root=Path('/kaggle/working/abd630');folder=root/str(k);cache=json.loads((folder/'cache.json').read_text())
def other(n):
 p=folder/(n+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[n][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
G=other('p')[cache['N']:,0];O=other('ref').reshape(83,32,4,512)[k::2].flatten(0,1)[:,:3];T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512) and len(G)==1328
D=(90*(G@T.T)).softmax(1);del G
b,c=V.transformer.resblocks[10:];a=c.attn;wq,wk,wv=a.in_proj_weight.chunk(3);bq,_,bv=a.in_proj_bias.chunk(3)
init=V.ln_pre(V.class_embedding+V.positional_embedding[0]);q0=F.linear(c.ln_1(init),wq,bq).view(12,64);bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
G=other('p')[cache['N']:].reshape(83,16,4,512)[I];Q=O[:,1].reshape(len(I),16,2,512);Z=(90*(Q@T.T)).softmax(-1)@T-T.mean(0)
A=t.empty((83,16,50,768),device='cuda')
for s0 in range(2):
 d=Path.cwd().parent/str(s0);path=d/'photo.bin';assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((d/'cache.json').read_text())['photo'][0]
 A[s0::2]=t.from_numpy(np.memmap(path,mode='c',dtype='<f4').reshape(-1,16,2,50,768)[:,:,1]).cuda()
x=A.flatten(0,1);G=other('p')[cache['N']:].reshape(83,16,4,512);z=c.ln_1(x)[:,1:];vals=F.linear(z,wv).reshape(len(x),49,12,64);W=a.out_proj.weight
alpha=F.linear(z,bank).softmax(1);score=alpha.mean(2)
def proj(v):
 h=F.linear(v,W);return ((h-h.mean(-1,keepdim=True))*V.ln_post.weight)@V.proj
msg=(alpha.unsqueeze(-1)*vals).sum(1).flatten(1);fp=F.normalize(proj(msg),dim=-1);err=float((fp-G[:,:,3].reshape(-1,512)).norm(dim=-1).max());print('err',err,flush=True);assert err<.00005
patch=proj(vals.flatten(2));patch=patch-patch.mean(1,keepdim=True);patch=F.normalize(patch-(patch*fp[:,None]).sum(-1,keepdim=True)*fp[:,None],dim=-1)

idx=score.argsort(1);shuf=idx[:,perm];dirs=[Q,Z];arrays=[]
for X in dirs:
 r=(F.normalize(X.flatten(0,2),dim=1)@patch.flatten(0,1).T).reshape(-1,1328,49);arms=[]
 for sel in [idx[:,:24],idx[:,-24:],shuf[:,:24],idx]:
  u=F.normalize(r.gather(2,sel[None].expand(len(r),-1,-1)),dim=-1).relu();joint=u.reshape(-1,2,1328,u.size(2)).flip(1).reshape_as(u)
  arms.append(t.stack([u.square().sum(-1),(u*joint).sum(-1)],-1))
 arrays.append(t.stack(arms,2))
values=t.stack(arrays,2).double();logp=((90*(Q.flatten(0,2)@T.T)).softmax(1).double()@D.double().T).log()
# Label and source lookup only in audit below.
ns=len(logp);cls=t.as_tensor(I,device='cuda').repeat_interleave(32);rows=t.arange(ns,device='cuda')[:,None];pos=cls[:,None]*16+t.arange(16,device='cuda');own=(rows%32//2==pos%16)
neg=logp.masked_fill(t.arange(1328,device='cuda')[None]//16==cls[:,None],t.inf);sort,order=neg.sort(1);base=logp[rows,pos];j=t.searchsorted(sort,base).clamp(1,1311);lo=sort[rows,j-1];hi=sort[rows,j];tol=np.log(1.05);ok=(lo<=base)&(base<=hi)&(base-lo<=tol)&(hi-base<=tol);w=(base-lo)/(hi-lo).clamp_min(1.e-12);w=w.clamp(0,1);checks=(base-t.lerp(lo,hi,w))[ok].abs().max().item();assert checks<1.e-8
# P747: nearest eligible negative with no gap cutoff. Ties prefer lower.
idx2=t.where((base-lo).abs()<=(base-hi).abs(),j-1,j);above=hi>base
assert (order[rows,idx2]//16!=cls[:,None]).all()
assert t.allclose((base-sort[rows,idx2]).abs(),t.minimum((base-lo).abs(),(base-hi).abs()))
near=sort[rows,idx2];took=near>base
# Exhaustive competitor search, independent of the bracket used in P746.
oldabove=above.clone();oldj=j.clone();g=sort[:,:1312][:,None,:]-base[:,:,None];assert t.isfinite(g).all()
near_ix=g.abs().argmin(-1);assert t.equal(sort[rows,near_ix],near)
j=g.masked_fill(g<=0,t.inf).argmin(-1);above=(g>0).any(2);assert (sort[rows,j][above]>base[above]).all()
wrong=(oldabove!=above)|(above&(sort[rows,j]!=sort[rows,oldj]));audit=t.stack([(wrong&~own).sum(),(wrong&own).sum(),((base<sort[:,0:1])&~own).sum(),((base>sort[:,1311:1312])&~own).sum(),((g==0).any(-1)&~own).sum(),(above&~own).sum()]);print('edge audit',audit.tolist(),flush=True)
stats=[];ns=[];dist=[]
for mask,pick in [(~own,idx2),(~own&took,idx2),(~own&~took,idx2),(~own&ok,idx2),(~own&~ok,idx2),(~own&above,j),(own,idx2)]:
 delta=values[rows,pos]-values[rows,order[rows,pick]];v=t.stack([delta,(delta>0).double()+0.5*(delta==0)],-1)
 stats.append((v*mask[...,None,None,None,None]).view(len(I),-1,2,4,2,2).sum(1).cpu().numpy());ns.append(mask.view(len(I),-1).sum(1).cpu().numpy());dist.append(((sort[rows,pick]-base)*mask).view(len(I),-1).sum(1).cpu().numpy())
np.savez_compressed('p748.npz',audit=audit.cpu().numpy(),ids=I,n=np.stack(ns),v=np.stack(stats),gap=np.stack(dist),err=err,hashes=[m['photo'][0],cache['ref'][0],cache['p'][0]]);print('done',np.sum(ns,axis=1))
