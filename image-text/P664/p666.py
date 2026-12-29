import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,5,512)).cuda()
P=load('p');T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

from experiments.one_sketch.evaluate import INPUT,data
cs=data.UNSEEN_CLASSES;cl=[sorted(cs['sketchy_'+str(h+1)]) for h in (0,1)];common=sorted(set(cl[0])&set(cl[1]));assert len(common)==4
keys=[];names=[];inputs=[];spl=[];pos=[]
for h in (0,1):
 m=json.loads((root/'expected.json').read_text())[h];d=root/str(h)
 def paths(mode,key):
  z=sorted(map(Path,data.collect_paths(INPUT,cl[h],mode)[0]));assert hashlib.sha256('\n'.join(a.relative_to(INPUT).as_posix()for a in z).encode()).hexdigest()==m[key];return z
 pos.append([a for a in paths('photo','psha') if a.parent.name in common]);files=paths('sketch','qsha')
 f=d/'q.bin';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((d/'cache.json').read_text())['q'][0];q=np.memmap(f,mode='c',dtype='f4').reshape(-1,5,512)
 for i,idx0 in enumerate(m['idx']):
  a=files[idx0];c=a.parent.name
  if c in common:keys.append(hashlib.sha256(str(a).encode()).hexdigest());names.append(common.index(c));spl.append([h,i]);inputs.append(q[i,0].copy())
assert pos[0]==pos[1] and len(keys)==320

if k==1:
 seen=set(keys[:160]);ii=[j for j,x in enumerate(names) if common[x]=='tree' and (j<160 or keys[j] not in seen)]
 qs=t.cat([t.from_numpy(np.stack([inputs[j] for j in ii])).cuda(),load('q')[:,0]])
 probs=post(qs);scores=[];b=t.where(labs==cl[k].index('saw'))[0];parts=[]
 for h in [0,1]:
  z=90*(P[:,h]@T.T);p=z.softmax(-1);scores.append(t.stack([p@w for w in probs]).cpu());u=z[b].double();parts.append((u-u.mean(1,keepdim=True)).logsumexp(1).cpu());del z,p
 d,f=scores;den=parts[1]-parts[0];delta=f[:,b].double().log()-d[:,b].double().log()
 assert len(ii)==78 and delta.isfinite().all()
 def ranks(x):
  o=((x[:78]+1)*.5).topk(N).indices;hit=labs[o]==cl[k].index('tree');n=int(hit[0].sum());r=t.where(hit)[1].view(78,n)+1
  return r,o.argsort(1)[:,b]+1
 r,a=ranks(d);s,c=ranks(f);l=t.arange(1,r.size(1)+1).double();w=l/(r*s)/len(l)
 def val(h,x):
  idx=t.searchsorted(h,x.contiguous());z=t.cat([w.flip(1).cumsum(1).flip(1),t.zeros(78,1)],1);return z.gather(1,idx)

 effect=100*(val(r,a)-val(s,c));first=effect[:40].mean(0);second=effect[40:].mean(0)
 yy=t.from_numpy(y);own=delta[78:][yy==cl[k].index('saw')].mean(0);unrel=delta[78:][(yy!=cl[k].index('saw'))&(yy!=cl[k].index('tree'))].mean(0)
 study=t.stack([first,second,delta[:40].mean(0),delta[40:78].mean(0),own,unrel,den],1)
 assert study.isfinite().all()
 np.savez_compressed('p666.npz',study=study.numpy(),effect=effect.sum(1).numpy(),ids=b.numpy(),sub=ii);print('done')
else:
 np.savez_compressed('p666.npz',skip=True);print('done')
