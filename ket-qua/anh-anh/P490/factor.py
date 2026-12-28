from pathlib import Path
import hashlib,json,sys,numpy as np,torch as t
k=int(sys.argv[1]);base=Path.cwd();n=(14179,12694)[k];m=json.loads(Path('encoded.json').read_text());assert m['nq']==n and m['beta']==90
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load(base.parents[1]/'residual350a'/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0].double();D=T-T.mean(0)
h=np.load('p478.npz');z=np.load('siblings479.npz');a=np.load('eval.npz');assert m['qsha']==str(z['qsha'])==str(h['qsha'])
i=z['idx'].astype(int);j=z['alt'].astype(int);y=a['q'][i];w=a['w'].astype(int);known=w>=0;assert known[y].all() and (a['q'][j.clip(min=0)][j>=0]==np.broadcast_to(y[:,None],j.shape)[j>=0]).all()
B=t.tensor(w.clip(min=0),device='cuda');A=D[B];norm=A.norm(dim=1);E=A/norm[:,None];inv=np.arange(len(w));inv[known]=np.roll(inv[known],1)
new=base.parents[1]/'parts484a'/str(k);meta=json.loads((new/'encoded.json').read_text());assert all(meta[a0]==m[a0] for a0 in ['qsha','model','nq','beta'])
x=t.tensor(np.fromfile(new/'features.bin','<f4').reshape(n,6,512),device='cuda',dtype=t.float64);C=x[:,1:];C=C*(90/C.sum(1).norm(dim=1))[:,None,None];err=(C.sum(1)/90-x[:,0]).abs().max();assert err<1e-5,err
v=len(T);q=np.memmap('posterior_q.bin','<f4','r',shape=(n,v));words=B;w=w[a['q']];y=a['q']
def project(p):
 c=C[i:i+len(p)];return (c[:,1]+c[:,2])@D.T,c[:,0]@D.T,c[:,2]@D.T,c[:,3]@D.T
res=[];off=t.arange(-16,17,device='cuda');off=off[off!=0]
for i in range(0,n,32):
 P=t.tensor(q[i:i+32],device='cuda');assert P.min()>0
 A=project(P);a=P.argsort(1,descending=True);r=a.argsort(1)[:,words];order=a.gather(1,(r[:,:,None]+off).clamp(0,v-1).flatten(1)).view(*r.shape,32)
 def auc(x):
  d=x[:,words,None]-x.gather(1,order.flatten(1)).view_as(order)
  return 2*(d>0).sum(2)+(d==0).sum(2)
 ranks=t.stack([(P>P[:,j,None]).sum(1)+1 for j in words],1)
 res.append(t.stack([ranks,r+1,*[auc(x) for x in A],*[x.argsort(1,descending=True).argsort(1)[:,words]+1 for x in A]],2).cpu().numpy())
 if i%2048==0:print(i,n)
res=np.concatenate(res);assert res.max()<=v
np.savez_compressed('p490.npz',res=res.astype('<u2'),w=w,y=y,qsha=m['qsha'],model=m['model'],bank=str(err.item()));print('done',n)
