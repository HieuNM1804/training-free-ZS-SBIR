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
  return t.cat([G@post(q[1]),q[1]]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,bank=sha(root/f'frozen{k}.pt'),guard=restrict())),flush=True);out=sys.stdout.buffer
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()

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
  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());assert info['sha']==cache['sha'];T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True);G=(90*(t.from_numpy(P[:,0].copy()).cuda()@T.T)).softmax(-1);records=[];check=[]
  bucket=[]
  for c,src,ids in pairs:
   qs=[];vs=[]
   for ix in ids:
    w.stdin.write(b'Q'+pixels(paths[ix]).tobytes());w.stdin.flush();z=t.from_numpy(np.frombuffer(w.stdout.read(4*(N+512)),'<f4').copy());vs.append(z[:N]);qs.append((90*(z[N:].cuda()@T.T)).softmax(0))
   bucket.append((c,qs,vs))
  w.stdin.close();assert w.wait()==0
  side=t.tensor([hashlib.sha256(b'p817:'+x.tobytes()).digest()[0]%2 for x in P[:,0]],dtype=t.long)
  folds=[(side==l).nonzero().flatten() for l in range(2)];sizes=t.stack([t.bincount(labels[ii].long(),minlength=len(C))for ii in folds]);assert sizes.min()>0 and sizes.sum()==N
  print('folds',sizes.sum(1).tolist(),flush=True);foldsout=[]
  for i,(c,qs,vs) in enumerate(bucket):
   for j in (i,20*(i//20)+(i+1)%20):
    c2,u,s=bucket[j];assert c2==c;Q=t.stack([qs[0],u[1]]);a,b=Q.topk(32).indices;g=t.zeros(len(T),dtype=t.long,device='cuda');g[a]+=1;g[b]+=2
    parts=t.arange(4,device='cuda')[:,None]==g;mass=(parts.float()@Q.T);tv=parts.float()@(Q[1]-Q[0]).abs();rows=[vs[0]]
    for m in range(1,15):
     v=t.where(((1<<g)&m).bool(),Q[1],Q[0]);rows.append((G@v).cpu())
    rows.append(s[1]);check.append(float((mass.sum(0)-1).abs().max()));assert check[-1]<1e-5
    foldsout.append([metrics.evaluate_batch([(r[ii],c)for r in rows],labels[ii],200 if k else 0,200)[:,0].tolist()for ii in folds])
    z=metrics.evaluate_batch([(row,c)for row in rows],labels,200 if k else 0,200);records.append([*z[:,0].tolist(),*mass.flatten().tolist(),*tv.tolist(),int(a[0]==b[0]),int(parts[3].sum())])
   if i%100==99:print(i+1,flush=True)
 np.savez_compressed('p817.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],detail=records,fap=np.array(foldsout,dtype=np.float32),side=side.numpy(),sizes=sizes.numpy(),checks=check,proof=[meta['qsha'],meta['psha'],cache['p'][0]],info=json.dumps(info),code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
