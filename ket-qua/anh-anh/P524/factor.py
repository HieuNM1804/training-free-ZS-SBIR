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
y=e['q'];n=len(y);Q=np.memmap(old/'posterior_q.bin','<f4','r',shape=(n,len(T)));raw=[];start=time.time()
for i in range(0,n,64):
 x=t.tensor(Q[i:i+64],device='cuda');l=x.log();assert t.isfinite(l).all();l=l-l.mean(1,keepdim=True);mat=t.stack([x,l],dim=1).flatten(0,1);scores=mat@P.T;kd=t.stack([((scores[::2]+1.)*.5).clamp(t.finfo(t.float32).eps,1.),scores[::2],scores[1::2]],dim=1).flatten(0,1)
 R=200 if k else N;order=kd.topk(R,sorted=True).indices;truth=t.tensor(y[i:i+64],device='cuda').repeat_interleave(3);rel=(g.cuda()[order]==truth[:,None]).float();pr=rel.cumsum(1)/t.arange(1,R+1,device='cuda');AP=(pr*rel).sum(1)/rel.sum(1).clamp_min(1);raw.append(t.stack([AP,rel[:,:200].mean(1),rel.sum(1)],1).view(-1,3,3).cpu().numpy())
 if i%2048==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p524.npz',scores=np.concatenate(raw),y=y,psha=ref['psha'],qsha=ref['qsha']);print('done',time.time()-start,flush=True)