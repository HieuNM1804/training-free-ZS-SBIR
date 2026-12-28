"""Offline, label-aware counterfactual. Not a retrieval method."""
import sys,time,hashlib,json,numpy as np,torch as t
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tf_sbir import metrics
t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.set_grad_enabled(False)
meta=json.loads(Path('encoded.json').read_text()); data=np.load('eval.npz');w=t.from_numpy(data['w']).long().cuda();y=t.from_numpy(data['q']).long();labels=t.from_numpy(data['p']).long();k=int(sys.argv[1]);nq=len(y);n=len(labels);cut=200 if k else n
assert meta['nq']==nq and n==meta['n']
start=time.time();ranks={};stats={}
def prep(s,cls):
 a=t.from_numpy(np.fromfile('posterior_'+s+'.bin','<f4').reshape(len(cls),32875)).cuda()
 assert (a>=0).all() and (a.sum(1)-1).abs().max()<1e-5
 v=t.nn.functional.pad(a,(0,len(w)));true=w[cls.cuda()];oov=true<0;true=t.where(oov,32875+cls.cuda(),true)
 idx=a.topk(5,1).indices;hit=idx==true[:,None];bad=~hit[:,0];miss=~hit.any(1);ranks[s]=[int(len(cls)),int(oov.sum()),int((~bad).sum()),int((~miss).sum())];print(s,ranks[s],flush=True)
 return v,idx,true,bad,miss,oov
Q=prep('q',y);P=prep('p',labels)
def swap(z,r,mode):
 v,idx,c,bad,miss,oov=z; use=(miss if 'miss' in mode else bad).clone()
 if 'fixed' in mode:use&=~oov
 i=use.nonzero().flatten();dst=idx[i,r[i]];src=c[i];u=v.clone();u[i,dst]=v[i,src];u[i,src]=v[i,dst]
 assert (u.sum(1)-1).abs().max()<1.e-5 and t.equal(u[i,src],v[i,dst])
 assert t.equal(u[:30].sort().values,v[:30].sort().values)
 return u
pos=t.arange(1,cut+1).float();roles={};ev=[]
def evaluate(tag,q,p):
 aps=[]
 for lo in range(0,nq,512):
  scores=(q[lo:lo+512]@p.T).cpu()
  idx=((scores+1)*.5).clamp(t.finfo(t.float32).eps,1).topk(cut,sorted=True).indices
  hit=labels[idx].eq(y[lo:lo+512,None]).float()
  ap=((hit.cumsum(1)/pos)*hit).sum(1)/hit.sum(1).clamp_min(1)
  if lo in [0,512] or lo+512>=nq:
   ref=metrics.evaluate_batch([(scores[i],int(y[lo+i])) for i in [0,-1+len(ap)]],labels,200 if k else 0,200 if k else 100)
   assert (ref[:,0]-ap[[0,-1]]).abs().max()<1.e-6
  aps.append(ap.numpy())
 a=np.concatenate(aps);roles[tag]=float(a.mean(dtype='float64')*100);ev.append(a)
 print(tag,roles[tag],round(time.time()-start,1),flush=True)
 Path('probe289.json').write_text(json.dumps(dict(scores=roles,ranks=ranks)))
def rank(z):
 v,idx,c,bad,miss,oov=z;val=v.gather(1,c[:,None]);r=(v>val).sum(1)+1;r[oov]=-1
 assert t.equal((r<=5)&~oov,~miss)
 return r.cpu().numpy()
np.savez_compressed('rank289.npz',q=rank(Q),p=rank(P))
rng=np.random.default_rng(42)
rq=t.tensor(rng.integers(5,size=nq),device='cuda');rp=t.tensor(rng.integers(5,size=n),device='cuda')
def blank(z,cls,r):
 v,idx,c,bad,miss,oov=z;i=(bad&~oov).nonzero().flatten();dst=idx[i,r[i]];u=v.clone();u[i,32875+cls.cuda()[i]]=v[i,dst];u[i,dst]=0
 assert t.equal(u[:30].sort().values,v[:30].sort().values)
 return u
qu=blank(Q,y,rq);pu=blank(P,labels,rp)
evaluate('shared',qu,pu);evaluate('erase_sketch',qu,P[0]);qu[:,32875:]=0
evaluate('erase_both',qu,pu)
np.savez_compressed('code289.npz',x=np.stack(ev,1),y=y.numpy());Path('done289.json').write_text(json.dumps(roles))
