import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);meta=json.loads(Path('cache.json').read_text());I=np.arange(83)[k::2];half=t.randperm(49)[:24]
def load(name,dims):
 p=Path(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name][0]
 a=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(len(I),16,*dims,50,512)).cuda();assert (a[...,:49,:].sum(-2)-a[...,49,:]).norm(dim=-1).max()<2e-5
 return a
G=t.empty(83,16,50,512,device='cuda')
for h in [0,1]:
 d=Path.cwd().parent/str(h);p=d/'photo.bin';assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((d/'cache.json').read_text())['photo'][0]
 G[h::2]=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,16,50,512).copy()).cuda()
G=G.flatten(0,1);X=load('ref',[2]);norm=t.nn.functional.normalize

def parts(z):
 g=norm(z[:,49],dim=1)
 c=z[:,:49]
 r=c-(c*g[:,None]).sum(2,keepdim=True)*g[:,None]
 return g,norm(r.flatten(1),dim=1).reshape_as(r)

root=Path('/kaggle/working/abd630');d=root/str(k);m=json.loads((d/'cache.json').read_text());assert m['sha']==meta['sha']
def get(name):
 p=d/(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==m[name][0]
 return t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,4,512)).cuda()
P=get('p')[m['N']:];Q=get('ref').view(83,32,4,512)[k::2].flatten(0,1)
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
g,R=parts(G);errP=t.norm(P[:,3]-g,dim=1).max();assert errP<3e-5,errP
post=lambda x:(90*(x@T.T)).softmax(-1)
B=post(P[:,0]);U=B@T
perm=t.randperm(512,device='cuda');sgn=t.randint(0,2,(512,),device='cuda')*2-1
L=t.arange(1328,device='cuda');v=[];checks=[]
def moments(M,x):
 z=(M@x[...,None]).squeeze(-1);e=z.square().sum(1);sk=-norm(z).pow(3).sum(1)
 return t.stack([e,sk],1)
for i,x in enumerate(X.reshape(-1,50,512)):
 f,S=parts(x[None]);f=f[0];src=int(I[i//32])*16+(i//2)%16
 a=post(Q[i,0]);cs=g@f;dd=B@a;log=dd.double().log();correct=L//16==src//16
 def ap(score):
  hit=correct[((score+1)*.5).topk(len(g)).indices].float();return (hit*hit.cumsum(0)/(L+1)).sum()/16
 checks.append(t.stack([ap(dd),ap(cs),(Q[i,3]-f).norm(),errP]))
 p=L[correct];n=L[~correct];z,o=log[n].sort();r=log[p];j=t.searchsorted(z,r).clamp(1,len(n)-1);lo,hi=z[j-1],z[j];ix=t.cat([p,n[o[j-1]],n[o[j]]]);u=norm(a@T-U[ix]);w=u[:,perm]*sgn
 rp=R[ix];rs=S.expand(len(ix),-1,-1)
 F=t.cat([log[ix,None],moments(rp,u),moments(rp,w),moments(rs,-u),moments(rs,-w),moments(rp,f.expand_as(u)),moments(rs,g[ix]),cs[ix,None]],1).reshape(3,16,-1)
 neg=t.lerp(F[1],F[2],((r-lo)/(hi-lo).clamp_min(1e-12)).clamp(0,1)[:,None]);delta=F[0]-neg
 rows=[]
 for eps in (1.05,1.01):
  match=(lo<r)&(r<hi)&(t.maximum(r-lo,hi-r)<np.log(eps))
  for same in (False,True):
   use=match&((p==src)==same);rows.append(t.cat([use.sum()[None],delta[use].sum(0)]))
 v.append(t.stack(rows))
checks=t.stack(checks);assert checks[:,2:].max()<3.e-5,checks.max(0).values
out=t.stack(v).reshape(len(I),32,4,-1).sum(1);assert out[:,:,1].abs().max()<1e-8
np.savez_compressed('p674.npz',v=out.cpu().numpy(),ids=I,checks=checks.cpu().numpy());print('done')
