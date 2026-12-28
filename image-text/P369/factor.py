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
prior=np.load('p353.npz');assert np.array_equal(prior['side'],side)
rd=t.Generator(device='cuda').manual_seed(42);ids=t.arange(len(T),device='cuda');diag=[]
def rot(x,b):
 u=t.linalg.qr(b.T)[0];fixed=(x@u)@u.T;z=x[1:]-fixed[1:];R=t.linalg.qr(z.T,mode='r').R
 h=t.randn(z.T.shape,generator=rd,device=x.device);h-=u@(u.T@h);a,r=t.linalg.qr(h);a*=r.diag().sign()
 return t.cat([x[:1],fixed[1:]+(a@R).T])
for i,x in enumerate(X):
 word=int(w[i]);valid=ids[ids!=word];v=x[:1];hot=t.tensor(oldtokens[i,0].astype('int64'),device='cuda');basis=t.cat([v,T[hot]])
 mir=2*((x@v.T)/(v@v.T))@v-x;mir[0]=v[0];row=[];dd=[];sels=[]
 for j,z in enumerate([x,mir,rot(x,v),rot(x,basis)]):
  err=(x@x.T-z@z.T).abs().max();assert err<2e-5
  L=90*(z@T.T);prob=L.softmax(1);top=prob.topk(32).indices
  if not j:
   assert np.array_equal(np.sort(top.cpu().numpy(),1),np.sort(oldtokens[i],1));q=prob[0];vals=q[valid].sort(descending=True,stable=True).values
  hit=(top==word).any(1);ok=(hit==hit[0]).cpu().numpy();scores=(prob@P.T).cpu()
  aa=np.stack([ap(scores,b,i).numpy() for b in (1,2)]);choice=np.where(ok,aa,-1.).argmax(1)
  if not j:assert np.array_equal(choice,prior['chosen'][i,1:])
  mats=prob.clone();out=[]
  for b,c in enumerate(choice):
   order=prob[c,valid].argsort(descending=True,stable=True);mats[b]=q;mats[b,valid[order]]=vals
  ds=(mats@P.T).cpu()
  for b,c in enumerate(choice):
   other=aa[1-b];out.append([other[0],ap(ds[b:b+1],2-b,i)[0].item(),other[c],other[ok].mean(),other[1:].mean()])
  row.append(out);sels.append(choice);dd.append([ok.sum(),float(err),float((L[1:]-L[:1]).std(1).mean()),float(((z-x)@basis.T).abs().max())])
 store.append(row);sel.append(sels);diag.append(dd)
 if i%125==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p369.npz',values=store,choices=sel,y=y,w=w,diag=diag);print('done',time.time()-start,flush=True)
