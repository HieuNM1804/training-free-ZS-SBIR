import torch as t,numpy as np,sys,json,hashlib,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working');base=root/'wrong308a'/str(k)
m=json.loads((base/'encoded.json').read_text());n=m['nq'];v=32875
assert n==(14179,12694)[k] and m['beta']==90
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load(root/f'residual350a/frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];assert T.shape==(v,512)
idx=t.arange(v,device='cuda');ns=[]
for seq in idx.split(512):
 S=T[seq]@T.T;S.scatter_(1,seq[:,None],-t.inf);ns.append(S.topk(32,1).indices)
N=t.cat(ns);assert not (N==idx[:,None]).any()
D=T.double()-T.double().mean(0);H=t.cat([D[a].mean(1)for a in N.split(256)])
b=(H*D).sum(1)/D.square().sum(1);R=H-b[:,None]*D;den=R.norm(dim=1)
assert (R*D).sum(1).abs().max()<1e-12 and den.min()>1e-6
q=np.memmap(base/'posterior_q.bin','<f4','r',shape=(n,v))
def project(P):
 z=P.double().log();z-=z.mean(1,keepdim=True);h=z[:,N].mean(2)
 return (h-z*b)/den,h
z=np.load(base/'eval.npz');y=z['q'];w=z['w'][y];words=t.tensor(z['w'],device='cuda').clamp_min(0)
res=[];off=t.arange(-16,17,device='cuda');off=off[off!=0]
for i in range(0,n,32):
 P=t.tensor(q[i:i+32],device='cuda');assert P.min()>0
 U,H0=project(P);a=P.argsort(1,descending=True);r=a.argsort(1)[:,words];order=a.gather(1,(r[:,:,None]+off).clamp(0,v-1).flatten(1)).view(*r.shape,32)
 def auc(x):
  d=x[:,words,None]-x.gather(1,order.flatten(1)).view_as(order)
  return 2*(d>0).sum(2)+(d==0).sum(2)
 ranks=t.stack([(P>P[:,j,None]).sum(1)+1 for j in words],1)
 res.append(t.stack((ranks,r+1,auc(U),auc(H0),U.argsort(1,descending=True).argsort(1)[:,words]+1),2).cpu().numpy())
 if i%2048==0:print(i,n)
res=np.concatenate(res);assert res.max()<=v
np.savez_compressed('p458.npz',res=res.astype('<u2'),w=w,y=y,qsha=m['qsha'],model=m['model'],neighbors=hashlib.sha256(N.cpu().numpy().tobytes()).hexdigest());print('done',n)
