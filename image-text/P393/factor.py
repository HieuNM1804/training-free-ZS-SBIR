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
perm=t.randperm(512,generator=t.Generator().manual_seed(42)).cuda();diag=[];rng=t.Generator(device="cuda").manual_seed(42)
def infer(x,h):
 v=x[0].double();b=h.double();q,R=t.linalg.qr((b[:-1]-b[-1]).T);assert R.diagonal().abs().min()>1e-8
 f=q@(q.T@v);g=q[perm];u=v-f;u=u/u.norm();err=(b@u).std();assert err<1e-9
 a=v/v.norm();c=a@u;sn=(1-c*c).clamp_min(0).sqrt()
 def tangent(d):
  h=d-a*(a@d);return h/h.norm()
 w=tangent(v-g@(g.T@v));m=tangent(t.randn(512,device=v.device,dtype=t.float64,generator=rng))
 z=t.stack([v,u,a*c+sn*w,a*c+sn*m,a*c-sn*m,v]).float();z=t.nn.functional.normalize(z,dim=1);z[0]=x[0]
 err=(z[1:5].double()@a-c).abs().max();assert err<1e-6 and (z.norm(dim=-1)-1).abs().max()<1e-6
 logits=90*(t.cat([z,z,z,z[:5]])@T.T)[:6];diff=logits[1:5]-logits[0];sd=diff.std(1,keepdim=True);assert sd.min()>0
 logits[1:5]=logits[:1]+diff*(sd.min()/sd)
 e=((logits[1:5]-logits[0]).std(1)-sd.min()).abs().max();assert e<2e-6
 return logits.softmax(1),t.cat([sd.flatten(),e[None]])
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
for i,x in enumerate(X):
 mat,info=infer(x,features[i,1:]);diag.append(info);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat[:5]])@P.T).cpu()[:6]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p393.npz',diag=t.stack(diag).cpu().numpy(),scores=raw,hit=hit,y=y);print('done',time.time()-start,flush=True)

