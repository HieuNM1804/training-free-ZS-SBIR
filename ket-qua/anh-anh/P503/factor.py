"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
obs=[];ranks=[];outside=[]
for i,x in enumerate(X):
 u=max(0,int(w[i]));L=(90*(x@T.T));D=L-L[:,u,None];mask=D>.0001
 ranks.append(((D>0).sum(1)+1).cpu().numpy());z=mask.float();S=z@z.T
 # Any two directions, with arbitrary per-query nonnegative coefficients: common outrankers and exact midpoint rank.
 outside.append((S+1).cpu().numpy().astype('uint16'))
 scales=x.norm(dim=1);assert (scales-1).abs().max()<.0001
 j,h=t.triu_indices(23,23,1,device=x.device)
 if int(w[i])>=0 and int(ranks[-1][0])>32:
  count=[((D[a]+D[b])>0).sum(1) for a,b in zip(j.split(48),h.split(48))]
  obs.append((t.cat(count)+1).cpu().numpy())
 else:obs.append(np.zeros(253,dtype='i4'))
np.savez_compressed('p503.npz',obs=np.array(obs,dtype='uint16'),common=outside,ranks=np.array(ranks,dtype='uint16'),y=y,wi=w,idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',flush=True)