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
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
newdir=Path.cwd();md=json.loads((newdir/'encoded.json').read_text());assert all(md[t]==mq[t]for t in ['nq','indices','qsha','model'])
features=t.from_numpy(np.fromfile('features.bin','<f4').reshape(n,50,512)).cuda()
assert (X[:,0]-features[:,0]).abs().max()<1e-5
s=t.arange(49,device='cuda');xy=t.stack([s//7,s%7],1);far=(xy[:,None]-xy[None]).abs().amax(2)>1
perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda();control=far[perm][:,perm]
def pair(v,h,m):
 # Every set of five different cells contains a non-neighbor pair.

 # Check if any of the first j cells was far from the j-th cell.
 first=t.stack([m[h[j],h[:j]].any(0) for j in range(1,5)]).int().argmax(0)+1
 return v.gather(0,first[None])[0]
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
for i,x in enumerate(X):
 L=features[i,1:]@T.T;v,h=L.topk(5,dim=0);f=pair(v,h,far);c=pair(v,h,control)
 if i%200==0:
  u,w0=t.where(far);assert t.equal(f[:100],t.minimum(L[u,:100],L[w0,:100]).amax(0))
 orig=(x@T.T)[0];same=(features[i]@T.T)[0]
 mat=(90*t.stack([orig,f,v[0],v[1],c,same])).softmax(1);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat[:5]])@P.T).cpu()[:6]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p383.npz',scores=raw,hit=hit,y=y);print('done',time.time()-start,flush=True)

