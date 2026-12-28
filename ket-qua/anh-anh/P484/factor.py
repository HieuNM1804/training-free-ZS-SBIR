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
s=np.load('p482.npz');u,l,r=s['u'],s['l'],s['r'];ok=(s['H']<=32)&(s['L']>512);u,l,r=u[ok],l[ok],r[ok];ids=t.tensor(np.unique(u),device='cuda');den=t.tensor(np.bincount(u,minlength=len(i)),device='cuda').clamp_min(1)
def avg(v):
 a=t.zeros((len(i),5,512),device='cuda',dtype=t.float64);a.index_add_(0,t.tensor(u,device='cuda'),C[j[u,v]]);return (a/den[:,None,None])[ids]
M=avg(l)-avg(r);ix=ids.cpu().numpy();e0=E[y[ix]];d0=D[h['h'][i[ix]].astype(int)];b=M@d0.transpose(1,2);perp=b-((M*e0[:,None,:]).sum(2)[:,:,None]*(d0*e0[:,None,:]).sum(2)[:,None,:]);assert t.isfinite(perp).all()
np.savez_compressed('p484.npz',terms=perp.cpu().numpy().astype('<f4'),raw=b.sum(1).cpu().numpy().astype('<f4'),idx=ix,qsha=m['qsha'],err=err.item());print('done',n,err.item())
