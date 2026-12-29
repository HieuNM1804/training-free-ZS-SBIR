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
 # Only evaluator sees class, source or second sketch. Compare two independently frozen rankings.
 Y=((raw+1)*.5).clamp(t.finfo(t.float32).eps,1)[:,:4];N=len(labels);L=labels.cuda();p=((L==c)&(t.arange(N,device='cuda')!=source)).nonzero().flatten();n=(L!=c).nonzero().flatten();g=L[n];counts=t.bincount(g,minlength=int(L.max())+1);assert len(p)>2 and counts[g].min()>1
 order=Y.topk(N).indices;rank=order.argsort(-1).cuda()+1;Y=Y.cuda();vals=[];errors=[]
 for slot in (0,1):
  A=Y[slot];B=Y[1-slot];r=rank[slot];z=r[:,p].double();R=[]
  for cut in [N,200]:
   if cut==200:
    ids=Y[slot].topk(200).indices.cuda();r=t.full_like(r,N+1);r.scatter_(1,ids,t.arange(1,201,device='cuda').expand(4,-1));z=r[:,p].double()
   denom=(r[:,L==c]<=cut).sum(1,keepdim=True).clamp_min(1)
   R.append((z<=cut)/(z*denom))
  stats=[]
  for h in range(4):
   W=t.stack(R)[:,h];E=(A[h,n][None]>A[h,p][:,None]).float();b=t.zeros((len(p),len(counts)),device='cuda');b.scatter_add_(1,g[None].expand(len(p),-1),E)
   # Each inverted pair is evaluated against every other eligible photo.
   mass=W@E.sum(1).double();pos=W@(E.double()@((len(p)-E.sum(0).double())/(len(p)-1)));mask=counts>0;cs=counts[mask].double();z=b[:,mask].double();neg=W@((z*(cs-z)/(cs-1)).sum(1))
   if audit:
    bad=E[0].nonzero().flatten()
    if len(bad):
     col=bad[0];sel=(g==g[col]);sel[col]=False
     errors.append(abs(float(1-E[0,sel].double().mean()-(counts[g[col]]-b[0,g[col]].double())/(counts[g[col]]-1))))
   ct=E.sum(1).double();null=W@(ct*((len(n)-ct)/(len(n)-1)))
   bins=cs.sort(descending=True).values;prior=bins.cumsum(0)-bins
   fill=t.minimum((ct[:,None]-prior[None]).clamp_min(0),bins[None]);dx=(ct*(ct-1)).clamp_min(1)
   cap=(fill*(fill-1)).sum(1)/dx;prob=(z*(z-1)).sum(1)/dx;chance=(cs*(cs-1)).sum()/(len(n)*(len(n)-1))
   good=(ct>=2)&(cap>chance+1e-12);assert (prob<=cap+1e-10).all() and (fill.sum(1)==ct).all()
   weight=W*(ct*good);scaled=(prob-chance)/(cap-chance).clamp_min(1e-12)
   stats.append(t.stack([mass,pos,neg,pos-neg,null,null-neg,weight.sum(1),weight@prob,weight@cap,weight.sum(1)*chance,weight@scaled],-1))
  vals.append(t.stack(stats).cpu().numpy())
 assert max(errors or [0.])<1e-9
 return np.stack(vals),max(errors or [0.])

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
