from pathlib import Path
import hashlib,json,sys,numpy as np,torch as t
k=int(sys.argv[1]);base=Path.cwd();n=(14179,12694)[k];m=json.loads(Path('encoded.json').read_text());assert m['nq']==n and m['beta']==90
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load(base.parents[1]/'residual350a'/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0].double();D=T-T.mean(0)
h=np.load('p478.npz');z=np.load('siblings479.npz');a=np.load('eval.npz');assert m['qsha']==str(z['qsha'])==str(h['qsha'])
i=z['idx'].astype(int);j=z['alt'].astype(int);y=a['q'][i];w=a['w'].astype(int);known=w>=0;assert known[y].all() and (a['q'][j.clip(min=0)][j>=0]==np.broadcast_to(y[:,None],j.shape)[j>=0]).all()
B=t.tensor(w.clip(min=0),device='cuda');A=D[B];norm=A.norm(dim=1);E=A/norm[:,None];inv=np.arange(len(w));inv[known]=np.roll(inv[known],1)
Z=np.memmap('posterior_q.bin','<f4','r',shape=(n,len(T)));v=[]
for b in range(0,n,128):
 x=t.tensor(Z[b:b+128],device='cuda',dtype=t.float64).log();x-=x.mean(1,keepdim=True);v.append((x[:,B]/norm).cpu().numpy())
v=np.concatenate(v);H=t.tensor(h['h'][i].astype(int),device='cuda');g=t.tensor(y,device='cuda');o=t.tensor(inv[y],device='cuda');rot=E[:,t.randperm(512,generator=t.Generator().manual_seed(42))];dot=lambda e:((D@e.T)[H,g[:,None]]).cpu().numpy()
coef=np.stack([v[j,y[:,None]],v[j,y[:,None]],v[j,inv[y][:,None]]]);coef[:,j<0]=0
np.savez_compressed('p481.npz',idx=i,scale=coef,axis=np.stack([dot(E),dot(rot),(D@E.T)[H,o[:,None]].cpu().numpy()]),qsha=m['qsha'],w=w);print('done',coef.shape)
