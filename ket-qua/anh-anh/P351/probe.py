import numpy as np,torch as t,json,sys
from pathlib import Path
k=int(sys.argv[1]);base=Path('/kaggle/working/residual350a')/str(k)
m=json.loads(Path('encoded.json').read_text());ref=json.loads((base/'done.json').read_text());assert all(m[a]==ref[a] for a in ['nq','indices','qsha','model'])
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile('features.bin','<f4').reshape(m['nq'],23,512)).cuda();assert t.isfinite(X).all()
e=np.load('classes.npz');y=e['q'][m['indices']];w=e['w'];r=[];a=[];h=[];z=[];err=[];b=t.tensor(w,device='cuda').long().clamp_min(0)
old=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);assert len(old)==len(y)
for i,x in enumerate(X):
 u=x@T.T;top=(90*u).softmax(-1).topk(32,1).indices
 err.append(int((np.sort(old[i],1)!=np.sort(top.cpu().numpy(),1)).any(1).sum()))
 order=u[0].argsort(descending=True,stable=True);rank=order.argsort();j=b[y[i]];q=rank[j];nei=order[t.arange(33,device='cuda')+(q-16).clamp(0,len(T)-33)];ids=t.cat([j.view(1),nei[nei!=j]])
 hit=t.zeros(len(T),device='cuda',dtype=t.bool);hit[top[1:].flatten()]=True
 d=(u[1:,ids]-u[:1,ids]);f=d/(x[1:]-x[:1]).norm(dim=1,keepdim=True).clamp_min(1e-10)
 r.append(rank[b]+1);h.append(hit[b]);a.append(hit[ids]);z.append(t.stack([f.max(0).values,d.max(0).values,f.abs().max(0).values,-f.min(0).values]))
print('changed',sum(err),flush=True);np.savez_compressed('null351.npz',y=y,w=w,r=t.stack(r).cpu().numpy().astype('uint16'),h=t.stack(h).cpu().numpy(),a=t.stack(a).cpu().numpy(),z=t.stack(z).cpu().numpy(),err=err);print('done',flush=True)
