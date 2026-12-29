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
  u=post(q[1]);return t.cat([G@u,u,q[1]]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,bank=sha(root/f'frozen{k}.pt'),guard=restrict())),flush=True);out=sys.stdout.buffer
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()

def diagnose(b,u,G,labels,c,q,P,T):
 ids=((1+b)*.5).topk(200).indices;y=(labels[ids]==c).cuda();p=P[ids];z=G[ids]*u.cuda();dom=z.argmax(1);v=z.sum(1);err=float((v-b[ids].cuda()).abs().max());i,j=t.where(y[:,None]&~y[None,:]&(dom[:,None]==dom[None,:]));d=t.zeros(2,13,dtype=t.float64)
 # Holding positions of each dominant token fixed, assign all positives to its first slots. Oracle only.
 eq=dom[:,None]==dom[None,:];oracle=eq.tril().sum(1)<=(eq&y[None,:]).sum(1);assert oracle.sum()==y.sum()
 def ap(h):return (h*h.double().cumsum(0)/t.arange(1,201,device='cuda')).sum()/h.sum().clamp_min(1)
 d[0,10]=ap(oracle)-ap(y);assert d[0,10]>=-1e-10
 kd=((1+b[ids])*.5).cuda();d[0,11]=(((j<i)&(kd[i]==kd[j])).double()/((i+1)*y.sum())).sum()
 d[0,12]=ap(y)
 if not len(i):return d.numpy(),err
 a=T[dom];perm=t.randperm(512,generator=t.Generator().manual_seed(42)).cuda()
 def tan(t0):
  x=q-(t0@q)[:,None]*t0;h=p-(t0*p).sum(1,keepdim=True)*t0
  return t.nn.functional.cosine_similarity(x,h)
 for row,mask in enumerate([i>=0,(v[i].log()-v[j].log()).abs()<.1]):
  l=i[mask];r=j[mask];w=(kd[r]>kd[l]).double()/((l+1)*y.sum());d[row,0]=len(l);d[row,1]=w.sum()
  for h,value in enumerate([v,p@q,tan(a),tan(a[:,perm])]):
   win=.5+.5*(value[l]-value[r]).sign();d[row,2+h]=win.sum();d[row,6+h]=w@win.double()
 return d.numpy(),err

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
  T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);G=(90*(t.from_numpy(P[:,0].copy()).cuda()@T.T)).softmax(-1)
  F=t.from_numpy(P[:,0].copy()).cuda()
  for c,s,ids in pairs:
   for ix in ids:
    w.stdin.write(b'Q'+pixels(paths[ix]).tobytes());w.stdin.flush();r=t.from_numpy(np.frombuffer(w.stdout.read(4*(N+32875+512)),'<f4').copy());b=r[:N];u=r[N:-512];assert r.isfinite().all()
    val=metrics.evaluate_batch([(b,c)],labels,200 if k else 0,200)[0];aps.append(float(val[0]));h.append(float(val[1]));d,err=diagnose(b,u,G,labels,c,r[-512:].cuda(),F,T);detail.append(d);checks.append(err)
   if len(aps)%200==0:print(len(aps),time.time()-tic,flush=True)
  w.stdin.close();assert w.wait()==0
 np.savez_compressed(Path(__file__).stem+'.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],detail=detail,ap=aps,p=h,checks=checks,proof=[meta['qsha'],meta['psha'],cache['p'][0]],info=json.dumps(info),code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
