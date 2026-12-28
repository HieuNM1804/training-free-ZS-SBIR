"""Offline, label-aware counterfactual. Not a retrieval method."""
import sys,time,hashlib,json,numpy as np,torch as t
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tf_sbir import metrics
t.set_num_threads(2);t.backends.cuda.matmul.allow_tf32=False;t.set_grad_enabled(False)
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
pos=t.arange(1,cut+1).float();roles={};ev=[];ties=[]
def evaluate(tag,q,p):
 aps=[];te=[]
 for lo in range(0,nq,512):
  scores=(q[lo:lo+512]@p.T).cpu()
  vv,idx=((scores+1)*.5).clamp(t.finfo(t.float32).eps,1).topk(cut,sorted=True)
  te.append((vv[:,1:]==vv[:,:-1]).float().mean(1).numpy())
  hit=labels[idx].eq(y[lo:lo+512,None]).float()
  ap=((hit.cumsum(1)/pos)*hit).sum(1)/hit.sum(1).clamp_min(1)
  if lo in [0,512] or lo+512>=nq:
   ref=metrics.evaluate_batch([(scores[i],int(y[lo+i])) for i in [0,-1+len(ap)]],labels,200 if k else 0,200 if k else 100)
   assert (ref[:,0]-ap[[0,-1]]).abs().max()<1.e-6
  aps.append(ap.numpy())
 a=np.concatenate(aps);roles[tag]=float(a.mean(dtype='float64')*100);ev.append(a);ties.append(float(np.concatenate(te).mean()))
 print(tag,roles[tag],round(time.time()-start,1),flush=True)
 Path('partial296.json').write_text(json.dumps(dict(scores=roles,ranks=ranks)))
x,_,word,_,_,oov=Q
x_y=x.gather(1,word[:,None]);values,ids=x.topk(64,dim=1)
P=P[0];p=t.nn.functional.normalize(P,dim=1)
codes=[4,8,16,32,64];details={}
def run(tag,v,cos=True):
 if cos:
  z=t.nn.functional.normalize(v,dim=1)
  assert (z.norm(dim=1)-1).abs().max()<2e-5
  evaluate(tag,z,p)
 else:evaluate(tag,v,P)
 np.savez_compressed('cos296.npz',x=np.stack(ev,1),y=y.numpy(),tags=np.array(list(roles)),ties=ties)
run('cos',x);run('dot',x,False)
u=t.empty_like(x)
for n in codes:
 u.zero_().scatter_(1,ids[:,:n],values[:,:n]);run('top'+str(n),u)
for n in codes:
 lo=values[:,n-1:n];hi=values[:,n-2:n-1];target=(lo+hi)*.5
 mask=(x_y<lo)&~oov[:,None] & (lo<target)&(target<hi)
 qy=t.where(mask,target,x_y);u.copy_(x).scatter_(1,word[:,None],qy)
 details[n]=int(mask.sum());run('floor'+str(n),u)
 if n==32:run('floor32dot',u,False)
Path('complete296.json').write_text(json.dumps(dict(scores=roles,ties=ties,details=details)));print('done')
