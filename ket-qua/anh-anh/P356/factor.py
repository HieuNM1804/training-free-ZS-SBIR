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
ref354=np.load('p354.npz')['values']
indices=P.topk(32,1).indices
head=t.zeros_like(P);head.scatter_(1,indices,P.gather(1,indices))
agg=[];maps=[(t.tensor(j,device='cuda')>>t.arange(5,device='cuda'))&1 for j in range(32)]
masks=t.stack(maps).float()
for i,x in enumerate(X):
 prob=(90*(x@T.T)).softmax(-1);word=int(w[i]);tok=prob.topk(32).indices.cpu().numpy()
 assert np.array_equal(np.sort(tok,1),np.sort(oldtokens[i],1))
 valid=ids[ids!=word];p0=prob[0,valid];mass=p0.sum();o=p0.argsort(descending=True,stable=True);base0=p0[o]
 row=[];ranks=[]
 for slot in (1,2):
  j=int(chosen[i,slot]);ev=3-slot;q=prob[j,valid];order=q.argsort(descending=True,stable=True)
  was=t.zeros_like(p0,dtype=t.bool);now=was.clone();was[o[:32]]=True;now[order[:32]]=True
  gidx=t.where(now,2*was.long(),3-2*was.long())
  nxt=t.empty_like(p0);nxt[order]=base0
  outside=~(now|was);end=prob[0].clone();end[valid]=nxt
  delta=end-prob[0];tail=t.zeros_like(delta);tail[valid]=delta[valid]*outside
  tailpos=tail.clamp_min(0);tailneg=tail.clamp_max(0)
  mats=prob.clone();mats[1]=end;mats[2]=delta-tail;mats[3]=tailpos;mats[4]=tailneg
  allscores=mats@P.T;h=mats@head.T
  # Five switches: sketch union, photo-only increasing/decreasing, weak-both increasing/decreasing.
  pieces=t.stack([allscores[2],h[3],h[4],allscores[3]-h[3],allscores[4]-h[4]])
  raw=allscores[0]+masks@pieces
  assert (raw[-1]-allscores[1]).abs().max()<1.e-5
  raw[0]=allscores[0];raw[-1]=allscores[1]
  evmask=parts[ev];scores=raw.cpu()[:,evmask];gold=g[evmask]==int(y[i]);cut=100 if k else scores.shape[1]
  dual=[]
  for vv in [((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.),scores]:
   rel=gold[vv.topk(cut,sorted=True).indices].float()
   ap=((rel.cumsum(1)/t.arange(1,cut+1).float())*rel).sum(1)/rel.sum(1).clamp_min(1)
   dual.append(np.stack([ap.numpy(),rel[:,:100].mean(1).numpy()]))
  row.append(dual);gap.append(abs(dual[0][:,[0,31]]-ref354[i,slot-1,:,:2]))
  mag=pieces.cpu()[:,evmask].abs()
  denom=mag.sum(0).clamp_min(1e-30)
  agg.append(np.stack([(mag[:,sel]/denom[sel]).mean(1).numpy() for sel in (gold,~gold)]))
 store.append(row)
 if i%200==0:print(i,time.time()-start,np.max(gap),flush=True)
np.savez_compressed('p356.npz',values=store,shares=agg,y=y,w=w,gap=gap,side=side);print('done',time.time()-start,flush=True)
