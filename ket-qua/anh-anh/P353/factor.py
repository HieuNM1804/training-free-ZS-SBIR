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
def ap(dot,j,i):
 vals=dot[:,parts[j]];cut=(100 if j else 200) if k else vals.shape[1]
 ids=((vals+1.)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut,sorted=True).indices
 rel=(g[parts[j]][ids]==int(y[i])).float()
 return ((rel.cumsum(1)/t.arange(1,cut+1).float())*rel).sum(1)/rel.sum(1).clamp_min(1)
for i,x in enumerate(X):
 prob=(90*(x@T.T)).softmax(-1);word=int(w[i]);tok=prob.topk(32).indices.cpu().numpy()
 assert np.array_equal(np.sort(tok,1),np.sort(oldtokens[i],1))
 rank=np.where(tok==word,np.arange(1,33),33).min(1)
 ok=(rank<=32)==(rank[0]<=32);exact=rank==rank[0];scores=(prob@P.T).cpu()
 aa=np.stack([ap(scores,j,i).numpy() for j in range(3)]);gap.append(abs(aa[0]-refAP[i]).max())
 row=[];choices=[];exact_alt=[]
 for src,ev in [(0,0),(1,2),(2,1)]:
  best=np.where(ok,aa[src],-1.).argmax();chosen=np.where(exact,aa[src],-1.).argmax()
  base0=prob[0];v=prob[best];r1=base0.clone();r2=v.clone()
  if word>=0 and best:
   r1[word]=0;r2[word]=0
   r1*=r2.new_tensor(1.)-v[word];r1/=base0.sum()-base0[word] if base0[word]<.99 else t.cat([base0[:word],base0[word+1:]]).sum()
   r2*=1-base0[word];r2/=v.sum()-v[word] if v[word]<.99 else t.cat([v[:word],v[word+1:]]).sum()
   r1[word]=v[word];r2[word]=base0[word]
  assert abs(float(r1.sum()-1))<3e-5 and abs(float(r2.sum()-1))<3e-5
  mats=prob.clone();mats[:4]=t.stack([base0,r1,r2,v]);z=ap((mats@P.T).cpu(),ev,i).numpy()[:4]
  assert max(abs(z[[0,3]]-aa[ev,[0,best]]))<2e-5
  row.append(z);choices.append(best);exact_alt.append(aa[ev,chosen])
 store.append(row);sel.append(choices);alt.append(exact_alt)
 if i%200==0:print(i,time.time()-start,max(gap),flush=True)
np.savez_compressed('p353.npz',quad=store,chosen=sel,exact=alt,y=y,w=w,gap=gap,side=side);print('done',time.time()-start,flush=True)
