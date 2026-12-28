"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
q=np.memmap(old/'posterior_q.bin','<f4','r',shape=(len(e['q']),32875));raw=[];times=[];start=time.time()
rank=t.from_numpy(q.copy()).topk(512,dim=1).indices[:,:32].clone();first=rank[:,0].numpy();rng=np.random.default_rng(42);pairs=[]
for j in np.unique(first):
 v=rng.permutation(np.flatnonzero(first==j));pairs.extend(v[:2*(len(v)//2)].reshape(-1,2))
idx=np.array(pairs).flatten();y=e['q'][idx];w=e['w'][y];H=rank[idx].numpy();print(len(idx),flush=True)
for i in range(0,len(idx),4):
 batch=idx[i:i+4];x=t.tensor(q[batch],device='cuda');a=rank[batch].cuda();b=a.reshape(-1,2,32).flip(1).reshape(-1,32);v=x.gather(1,a);shared=(a[:,:,None]==b[:,None,:]).any(-1);assert shared[:,0].all()
 put=lambda j,v:t.zeros_like(x).scatter_(1,j,v)
 both=put(a,v*shared);own=put(a,v*(~shared));mat=t.stack([x,x-both,x-put(a[:,:1],v[:,:1]),both+own,own],1);mass=mat.sum(2);times.extend(mass.cpu().numpy());mat[:,1:]=t.where(mass[:,1:,None]>0,mat[:,1:]/mass[:,1:,None].clamp_min(1e-30),x[:,None]);mat=mat.flatten(0,1)
 scores=(t.cat([mat,mat.new_zeros((23-len(mat),mat.size(1)))])@P.T).cpu()[:len(mat)]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 rel=(g[order]==t.as_tensor(y[i:i+4]).repeat_interleave(5)[:,None]).float();ap=rel.cumsum(1)/t.arange(1,N+1)*rel
 raw.extend(t.stack([ap[:,:c].sum(1)/rel[:,:c].sum(1).clamp_min(1) for c in [N,200]]+[rel[:,:200].mean(1)],1).view(-1,5,3).numpy())
 if i%2000==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p516.npz',scores=raw,mass=times,h=H,idx=idx,y=y,w=w,psha=ref['psha'],qsha=ref['qsha']);print('done',flush=True)