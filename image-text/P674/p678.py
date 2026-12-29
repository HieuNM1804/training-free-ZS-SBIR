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

K=norm(X.reshape(-1,50,512)[:,49]).view(len(I),32,512)
def align(z,i):
 # z is (64 photos,32 sketches,49 patch directions)
 return (z[:,i,None]*z).sum(-1)
def triangle(Z,p,n):
 x=Z[n]-Z[p,None];r,ix=x.abs().amax(2).sort(1);x=x.gather(1,ix[...,None].expand_as(x))
 a=t.atan2(x[:,:,1],x[:,:,0]);a=(a-a[:,:1]+np.pi)%(2*np.pi)-np.pi
 l,i=a.cummin(1);u,j=a.cummax(1);ok=u-l>np.pi
 h=ok.long().argmax(1)[:,None];valid=ok.any(1);e=t.cat([h*0,i.gather(1,h),j.gather(1,h)],1)
 e=n[ix.gather(1,e)];D=Z[e]-Z[p,None];b=D.roll(1,1);c=D.roll(-1,1);w=b[:,:,0]*c[:,:,1]-c[:,:,0]*b[:,:,1]
 w=t.where(valid[:,None],w/w.sum(1,keepdim=True),t.zeros_like(w));dist=t.where(valid,r.gather(1,h).flatten(),1e9)
 assert w.min()>-1e-7 and (w[:,:,None]*D).sum(1).abs().max()<1e-7
 return e,w,dist
for i,x in enumerate(X.reshape(-1,50,512)):
 f,S=parts(x[None]);f=f[0];src=int(I[i//32])*16+(i//2)%16
 a=post(Q[i,0]);cs=g@f;dd=B@a;log=dd.double().log();correct=L//16==src//16
 def ap(score):
  hit=correct[((score+1)*.5).topk(len(g)).indices].float();return (hit*hit.cumsum(0)/(L+1)).sum()/16
 checks.append(t.stack([ap(dd),ap(cs),(Q[i,3]-f).norm(),errP]))
 p=L[correct];n=L[~correct];Z=t.stack([log/.25,cs.double()/.025],1);e,w,r=triangle(Z,p,n)
 ix=t.cat([p[:,None],e],1).flatten();A=K[i//32];a0=i%32;Z1=g[ix]@A.T
 self_map=norm(R[ix]@A[a0],dim=1)
 def compare(D):
  B=norm(R[ix]@D.T,dim=1);c=(self_map[:,:,None]*B).sum(1)
  return t.stack([c,c.square(),c.clamp_min(0).square(),c.clamp_max(0).square()],2)
 aa=compare(A);bb=sum(compare(K[(i//32+j)%len(K)]) for j in range(1,9))/8
 pos=t.arange(32,device='cuda')//2;mask=(pos!=a0//2)&(pos!=p[:,None]%16);assert mask.sum(1).min()==28
 def other(T):return (T.reshape(16,4,32,4)*mask[:,None,:,None]).sum(2)/mask.sum(1)[:,None,None]
 F=t.cat([Z[ix].view(16,4,2),other(aa),other(bb)],2)
 delta=F[:,0]-(w[:,:,None]*F[:,1:]).sum(1);rows=[]
 for eps in [1.,.5,2.]:
  for same in (False,True):
   use=(r<=eps)&((p==src)==same);rows.append(t.cat([use.sum()[None],delta[use].sum(0)]))
 v.append(t.stack(rows))
checks=t.stack(checks);assert checks[:,2:].max()<3.e-5,checks.max(0).values
out=t.stack(v).reshape(len(I),32,6,-1).sum(1);assert out[:,:,1:3].abs().max()<1e-8
np.savez_compressed('p678.npz',v=out.cpu().numpy(),ids=I,checks=checks.cpu().numpy());print('done')
