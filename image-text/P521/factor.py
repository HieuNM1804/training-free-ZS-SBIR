"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
new=root/'geometry521a'/str(k);meta=json.loads((new/'encoded.json').read_text());assert all(meta[a]==m[a]for a in ['qsha','model','nq','indices'])
raw=t.from_numpy(np.fromfile(new/'features.bin','<f4').reshape(n,97,512)).cuda();err=float((raw[:,0]-X[:,0]).abs().max());assert err<1e-5
h=raw[:,1:].reshape(n,12,-1);u=h[:,:,:768];b=h[:,:,768:1536];G=h[:,:,1536:3937].reshape(n,12,49,49);diag=G.diagonal(dim1=2,dim2=3);off=G-t.diag_embed(diag)
rng=np.random.default_rng(42);p=t.tensor(np.stack([rng.permutation(49) for _ in range(n)]),device='cuda');v=t.arange(n,device='cuda');R=G.transpose(0,1)[:,v[:,None,None],p[:,:,None],p[:,None,:]].transpose(0,1);assert R.shape==G.shape
D=t.nn.functional.normalize;winner=t.cat([(z@T.T).argmax(1)for z in X[:,0].split(32)]).cpu().numpy()
Z=t.cat([D(q.flatten(2),dim=2).transpose(0,1)@D(q.flatten(2),dim=2).permute(1,2,0) for q in [u,b,G,R,diag,off]]+[ (X[:,0]@X[:,0].T)[None] ])
i,j=np.where(winner[:,None]==winner);np.savez_compressed('p521.npz',sim=Z[:,i,j].cpu().numpy(),i=i,j=j,y=y,w=w,idx=m['indices'],win=winner,err=err,qsha=m['qsha']);print('done',err,len(i),flush=True)
