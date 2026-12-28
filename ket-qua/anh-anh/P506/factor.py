"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
new=root/'spatial506a'/str(k);meta=json.loads((new/'encoded.json').read_text());assert all(meta[a]==m[a] for a in ['qsha','model','nq','beta','indices'])
part=np.memmap(new/'features.bin','<f4','r',shape=(n,589,512));err=abs(part[:,0]-X[:,0].cpu().numpy()).max();assert err<1e-5
shift=t.tensor(np.random.default_rng(42).integers(0,49,12),device='cuda');idx=(shift[:,None]+t.arange(49,device='cuda'))%49
rows=[];ids=[]
for i,x in enumerate(X):
 j=(90*(x@T.T))[0].topk(32).indices;id0=t.from_numpy(part[i,1:].copy()).cuda();w0=T[j];H=(id0@w0.T).reshape(12,49,32).double();H=H-H.mean(1,keepdim=True)
 def test(Z):
  diag=Z.square().sum((0,1));return Z.sum(0).square().sum(0)/diag.clamp_min(1e-18)-1
 ctrl=H[t.arange(12,device='cuda')[:,None],idx];assert (H.square().sum((0,1))-ctrl.square().sum((0,1))).abs().max()<1e-6
 rows.append(t.stack([test(H),test(ctrl)]).cpu().numpy());ids.append(j.cpu().numpy())
np.savez_compressed('p506.npz',v=rows,h=ids,y=y,w=w,err=err,idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',err,flush=True)