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
rec=[]
for j in [0,1]:
 photo=post(P[:,j]);rows=[]
 for x,i in zip(inputs,names):
  s=(photo@post(t.from_numpy(x).cuda())).cpu();b=cl[k].index(common[i]);o=((s+1)*.5).topk(N).indices;lab=labs[o];hit=lab==b;r=t.where(hit)[0]+1
  cnt=t.nn.functional.one_hot(lab,len(cl[k]));cnt[:,b]=0;cnt=cnt.cumsum(0)[hit];assert (r==cnt.sum(1)+t.arange(1,len(r)+1)).all()
  rows.append(t.cat([r[:,None],cnt],1).numpy().astype('i2'))
 rec.append(np.concatenate(rows));del photo
np.savez_compressed('p665.npz',x=np.stack(rec),lens=[len(v) for v in rows],names=cl[k],keys=keys);print('done')
