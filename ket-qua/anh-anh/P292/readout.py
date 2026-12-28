import sys,json,torch as t,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p))
from experiments.one_sketch.paths import banks
k=int(sys.argv[1]);cache=Path('/kaggle/working/rank288a')/str(k)
m=json.loads(Path('encoded.json').read_text());ref=json.loads((cache/'encoded.json').read_text());assert all(m[h]==ref[h] for h in ['qsha','model','nq']);n=m['nq']
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');w=t.jit.load(str(ck),map_location='cpu').state_dict();T,_=banks(w)
d=np.load(cache/'eval.npz');word=t.tensor(d['w'][d['q']],device='cuda').long();v=t.tensor(np.fromfile('readouts.bin','<f4').reshape(n,24,512),device='cuda');from tf_sbir import metrics
import time
nq=len(v);labels=t.tensor(d['p']).long();y=t.tensor(d['q']).long();n=len(labels);cut=200 if k else n
start=time.time();ranks={}
P=t.from_numpy(np.fromfile(cache/'posterior_p.bin','<f4').reshape(n,32875)).cuda()
assert (P.sum(1)-1).abs().max()<1e-5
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
 Path('read292.json').write_text(json.dumps(dict(scores=roles,ranks=ranks)))
for i,tag in enumerate(['DD','native','pre_mlp12']):
 Q=t.cat([(90*(chunk@T.T)).softmax(-1) for chunk in v[:,i].split(128)])
 evaluate(tag,Q,P)
 del Q
np.savez_compressed('read292.npz',x=np.stack(ev,1),y=y.numpy());print('done')
