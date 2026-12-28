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
rng=np.random.default_rng(42);side=np.zeros(N,dtype=bool)
for c in np.unique(y):
 ids=rng.permutation(np.where(e['p']==c)[0]);side[ids[::2]]=True
parts=[np.ones(N,bool),side,~side];refAP=np.concatenate([np.load(f)['x'] for f in sorted(base.glob('part*.npz'))])[:,1:,0]
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();store=[];sel=[];gap=[];alt=[]
prior=np.load('p353.npz');assert np.array_equal(prior['side'],side) and np.array_equal(prior['y'],y)
chosen=prior['chosen']; old_ap=prior['quad'];ids=t.arange(len(T),device='cuda'); vcount=len(T)
for i,x in enumerate(X):
 prob=(90*(x@T.T)).softmax(-1);word=int(w[i]);tok=prob.topk(32).indices.cpu().numpy()
 assert np.array_equal(np.sort(tok,1),np.sort(oldtokens[i],1))
 valid=ids[ids!=word];p0=prob[0,valid];mass=p0.sum();o=p0.argsort(descending=True,stable=True);base0=p0[o]
 mats=prob.clone();row=[];ranks=[]
 for slot in (1,2):
  j=int(chosen[i,slot]);b=5*(slot-1);q=prob[j,valid];order=q.argsort(descending=True,stable=True)
  val=q[order]*(mass/q.sum());mats[b:b+5]=prob[0].expand(5,-1)
  mats[b+1,valid[order]]=base0;mats[b+2,valid[o]]=val;mats[b+3,valid[order]]=val
  first,second=valid[o[0]],valid[order[0]];mats[b+4,first]=prob[0,second];mats[b+4,second]=prob[0,first]
  ranks.append(int((o==order[0]).int().argmax())+1)
 assert (mats[:10].sum(1)-1).abs().max()<3e-5 and (word<0 or (mats[:10,word]==prob[0,word]).all())
 scores=(mats@P.T).cpu()
 for slot in (1,2):
  ev=3-slot;b=5*(slot-1);vals=scores[b:b+5,parts[ev]];cut=100 if k else vals.shape[1]
  ids2=((vals+1.)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut,sorted=True).indices
  rel=(g[parts[ev]][ids2]==int(y[i])).float()
  ap=((rel.cumsum(1)/t.arange(1,cut+1).float())*rel).sum(1)/rel.sum(1).clamp_min(1)
  z=ap.numpy();row.append(np.stack([z,rel[:,:100].mean(1).numpy()]))
  gap.append(np.abs(z[[0,3]]-old_ap[i,slot,[0,2]]))
 store.append(row);alt.append(ranks)
 if i%200==0:print(i,time.time()-start,np.max(gap,axis=0),flush=True)
np.savez_compressed('p354.npz',values=store,ranks=alt,y=y,w=w,gap=gap,side=side);print('done',time.time()-start,flush=True)
