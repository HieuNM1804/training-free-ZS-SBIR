from pathlib import Path
import numpy as np,torch as t,sys,json,hashlib,subprocess as sp,time
from experiments.one_sketch.worker import CHECKPOINT_SHA,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD,receive,restrict
from experiments.one_sketch.abd import encode
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
@t.inference_mode()
def worker():
 N=int(sys.argv[3]);ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert sha(ck)==CHECKPOINT_SHA
 w=t.jit.load(str(ck),map_location='cpu').state_dict()
 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 del w
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
 P=t.from_numpy(np.frombuffer(sys.stdin.buffer.read(N*2*512*4),'<f4').copy().reshape(N,2,512)).cuda()
 def post(x):return (90*(x@T.T)).softmax(-1)
 G=post(P[:,0])
 def score(raw):
  q=encode(V,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)[0]
  return t.stack([G@post(q[0]),G@post(q[1]),P[:,0]@q[0],P[:,0]@q[1],P[:,1]@q[2]]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,bank=sha(root/f'frozen{k}.pt'),guard=restrict())),flush=True);out=sys.stdout.buffer
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()

def diagnose(raw,labels,c,source,audit):
 Y=((raw+1)*.5).clamp(t.finfo(raw.dtype).eps,1).cuda();L=labels.cuda();p=((L==c)&(t.arange(len(L),device='cuda')!=source)).nonzero().flatten();n=(L!=c).nonzero().flatten();g=L[n];counts=t.bincount(g,minlength=int(L.max())+1);out=[];err=[]
 def avg(x):
  v=t.zeros(len(counts),device='cuda',dtype=t.float64);v.scatter_add_(0,g,x.double());return v[counts>0]/(counts[counts>0]*len(p))
 for h in range(5):
  es=[];mom=[]
  for slot in range(2):
   y=Y[slot,h];a=y[p,None];b=y[n][None];e=(b>a).float()+.5*(b==a).float();es.append(e)
   mom.append(t.stack([avg(e.sum(0)),avg(e.square().sum(0)),avg((b==a).float().sum(0))]))
  P,M,T=t.stack(mom).unbind(1);mu=P.mean(0);D=.5*avg((es[0]-es[1]).square().sum(0));G=(M-P.square()).mean(0);V=M.mean(0)-mu.square()
  H=.5*(es[0]+es[1]);cs=counts[counts>0];rows=t.zeros((len(p),len(counts)),device='cuda');rows.scatter_add_(1,g[None].expand(len(p),-1),H)
  bp=(rows[:,counts>0].double()/cs).var(0,unbiased=False);bn=avg(H.sum(0).double().square()/len(p))-mu.square();B=avg(H.square().sum(0))-mu.square();cross=B-bp-bn
  both=avg(((es[0]==1)&(es[1]==1)).float().sum(0));single=.5*avg(((es[0]==1)^(es[1]==1)).float().sum(0));ties=.5*T.mean(0)
  vals=t.stack([mu,bp,bn,cross,B,both,single,ties]);assert abs(mu-both-single-ties).max()<1e-8 and abs(B-(V-D/2)).max()<1e-8
  if audit:
   e=H[:,g==g[0]].double();r=e.mean(1,keepdim=True);col=e.mean(0,keepdim=True);m=t.stack([e.mean(),r.var(unbiased=False),col.var(unbiased=False),(e-r-col+e.mean()).var(unbiased=False),e.var(unbiased=False)]);err.append(float(abs(vals[:5,0]-m).max()))
  out.append((vals*counts[counts>0]).sum(1).cpu().numpy()/len(n))
 assert max(err or [0.])<1e-8
 return out,max(err or [0.])

@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)])
 def collect(mode):
  paths=sorted(map(Path,data.collect_paths(INPUT,C,mode)[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta[{'sketch':'qsha','photo':'psha'}[mode]];return paths
 paths=collect('sketch');ph=collect('photo');bank={(x.parent.name,x.stem):i for i,x in enumerate(ph)}
 cache=json.loads(Path('cache.json').read_text());assert sha(Path('p.bin'))==cache['p'][0];P=np.memmap('p.bin',mode='r',dtype='<f4').reshape(-1,4,512)[:N][:,[0,2]]
 labels=t.from_numpy(np.load('labels.npz')['p']);assert len(labels)==N and [C[i]for i in labels]==[x.parent.name for x in ph]
 groups={};pairs=[]
 for i in sorted(range(len(paths)),key=lambda j:hashlib.sha256(('767:'+paths[j].parent.name+'/'+paths[j].name).encode()).digest()):
  f=paths[i];key=(f.parent.name,f.stem.rsplit('-',1)[0]);
  if key in bank:groups.setdefault(bank[key],[]).append(i)
 for c in range(len(C)):
  choose=[(c,s,b[:2])for s,b in groups.items() if labels[s]==c and len(b)>1][:20];assert len(choose)==20;pairs.extend(choose)
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==cache['sha'];aps=[];h=[];detail=[];checks=[];tic=time.time()
  for j,(c,s,ids) in enumerate(pairs):
   scores=[]
   for ix in ids:
    w.stdin.write(b'Q'+pixels(paths[ix]).tobytes());w.stdin.flush();b=t.from_numpy(np.frombuffer(w.stdout.read(20*N),'<f4').copy().reshape(5,N));assert b.isfinite().all();scores.append(b)
    val=metrics.evaluate_batch([(row,c)for row in b],labels,200 if k else 0,200);aps.append(val[:,0].numpy());h.append(val[:,1].numpy())
   d,err=diagnose(t.stack(scores),labels,c,s,j%20==0);checks.append(err);detail.append(d)
   if j%50==0:print(j,round(time.time()-tic,1),flush=True)
  w.stdin.close();assert w.wait()==0
 np.savez_compressed(Path(__file__).stem+'.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],detail=detail,ap=aps,p=h,checks=checks,proof=[meta['qsha'],meta['psha'],cache['p'][0]],info=json.dumps(info),code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
