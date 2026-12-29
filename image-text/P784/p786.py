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
  u=post(q[1]);return t.cat([G@u,u]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,bank=sha(root/f'frozen{k}.pt'),guard=restrict())),flush=True);out=sys.stdout.buffer
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()

def diagnose(b,u,G,labels,c):
 kd=(b+1)*.5;ids=kd.topk(200).indices;y=labels[ids]==c;pos=y.sum();ii,jj=t.where((y[:,None]!=y[None,:])&(kd[ids][:,None]>kd[ids][None,:]));r=np.zeros(10)
 if not len(ii):return r,0.
 wrong=y[jj].numpy();w=(1/((jj+1).double()*t.where(y[jj],pos,200-pos))).numpy();i,j=ii.cuda(),jj.cuda();u=u.cuda();x=G[ids.cuda()]*u;v=x.sum(1);err=float(abs(v-b[ids].cuda()).max());assert err<2e-5
 m=x.argmax(1)[i];flip=(v[i].double()-x[i,m].double()<v[j].double()-x[j,m].double()).cpu().numpy();z=(x[i,m]/v[i]).cpu().numpy();ratio=(v[i]/v[j]).log().cpu().numpy()
 cells=np.stack([np.floor(np.log2(jj.numpy()+1)),np.floor(ratio*4),np.floor(z*20)],1);_,idx=np.unique(cells,axis=0,return_inverse=True);idx=idx.ravel()
 pair=[]
 for side in (wrong,~wrong):
  wt=w*side;den=np.bincount(idx,wt);num=np.bincount(idx,wt*flip);pair.append((den,num/np.maximum(den,1e-12)))
 (A,a),(B,b)=pair;h=np.minimum(A,B);r[:]=[A.sum(),A@a,B.sum(),B@b,h.sum(),h@a,h@b,h@(a-b),wrong.sum(),len(wrong)-wrong.sum()]
 return r,err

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
  for c,s,ids in pairs:
   for ix in ids:
    w.stdin.write(b'Q'+pixels(paths[ix]).tobytes());w.stdin.flush();r=t.from_numpy(np.frombuffer(w.stdout.read(4*(N+32875)),'<f4').copy());b=r[:N];u=r[N:];assert r.isfinite().all()
    val=metrics.evaluate_batch([(b,c)],labels,200 if k else 0,200)[0];aps.append(float(val[0]));h.append(float(val[1]));d,err=diagnose(b,u,G,labels,c);detail.append(d);checks.append(err)
   if len(aps)%200==0:print(len(aps),time.time()-tic,flush=True)
  w.stdin.close();assert w.wait()==0
 np.savez_compressed(Path(__file__).stem+'.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],detail=detail,ap=aps,p=h,checks=checks,proof=[meta['qsha'],meta['psha'],cache['p'][0]],info=json.dumps(info),code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
