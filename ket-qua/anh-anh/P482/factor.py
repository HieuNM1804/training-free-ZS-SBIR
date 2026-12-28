from pathlib import Path
import hashlib,json,sys,numpy as np,torch as t
k=int(sys.argv[1]);base=Path.cwd();n=(14179,12694)[k];m=json.loads(Path('encoded.json').read_text());assert m['nq']==n and m['beta']==90
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load(base.parents[1]/'residual350a'/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0].double();D=T-T.mean(0)
h=np.load('p478.npz');z=np.load('siblings479.npz');a=np.load('eval.npz');assert m['qsha']==str(z['qsha'])==str(h['qsha'])
i=z['idx'].astype(int);j=z['alt'].astype(int);y=a['q'][i];w=a['w'].astype(int);known=w>=0;assert known[y].all() and (a['q'][j.clip(min=0)][j>=0]==np.broadcast_to(y[:,None],j.shape)[j>=0]).all()
B=t.tensor(w.clip(min=0),device='cuda');A=D[B];norm=A.norm(dim=1);E=A/norm[:,None];inv=np.arange(len(w));inv[known]=np.roll(inv[known],1)
Z=np.memmap('posterior_q.bin','<f4','r',shape=(n,len(T)));log=t.tensor(Z,device='cuda',dtype=t.float64).log();log-=log.mean(1,keepdim=True)
label=t.tensor(a['q'],device='cuda').long();Y=B[label];Ddot=E@D.T;ids=t.arange(n,device='cuda');scale=log[ids,Y]/norm[label]
rank=(log>log[ids,Y,None]).sum(1).cpu().numpy()+1
u,l,r=np.where((j[:,:,None]>=0)&(j[:,None,:]>=0)&(rank[j][:,:,None]<=32)&(rank[j][:,None,:]>512));ok=(l>0)&(r>0);u,l,r=u[ok],l[ok],r[ok]
def cross(x,v):
 out=[];err=[]
 for b in range(0,len(x),128):
  s=t.tensor(x[b:b+128],device='cuda');d=t.tensor(v[b:b+128],device='cuda');c=label[s];row=t.arange(len(s),device='cuda');assert t.equal(c,label[d]);p=log[d]+(scale[s]-scale[d])[:,None]*Ddot[c];err.append((p[row,Y[s]]-log[s,Y[s]]).abs().max());out.append((p>p[row,Y[s],None]).sum(1)+1)
 assert t.stack(err).max()<1e-10;return t.cat(out).cpu().numpy()
x=j[u,l];v=j[u,r];H=cross(x,v);L=cross(v,x)
np.savez_compressed('p482.npz',u=u,l=l,r=r,H=H,L=L,rank=rank,scale=scale.cpu().numpy(),qsha=m['qsha']);print('done',len(u),int(((H<=32)&(L>512)).sum()))
