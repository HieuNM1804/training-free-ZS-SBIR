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
 Z=T.double()-T.double().mean(0)
 U,S,Vh=t.linalg.svd(Z,full_matrices=False,driver='gesvd');v=S.square()/len(T);assert v.min()>0
 eye=t.eye(512,device='cuda',dtype=t.float64);A=(Vh.T/S)@U.T;B=Vh.T@U.T
 err=float(t.stack([(A@Z-eye).abs().max(),(B@B.T-eye).abs().max()]).max());assert err<1e-7,(err,v.min(),v.max())
 flip=t.randint(2,(512,),generator=t.Generator().manual_seed(42)).double().cuda()*2-1
 ctrl=((Vh.T*flip[:,None])/S.square())@(Vh*flip)@Z.T
 def transform(x,F):
  y=x.double()@F
  return (y*(x.double()@Z.T).std(-1,keepdim=True)/y.std(-1,keepdim=True)).float()
 def prob(x):return (90*(x@T.T)).softmax(-1)
 P=t.from_numpy(np.frombuffer(sys.stdin.buffer.read(N*512*4),'<f4').copy().reshape(N,512)).cuda()
 G=prob(P);
 def gallery(F):
  g=t.empty_like(G)
  for i in range(0,N,128):g[i:i+128]=(90*transform(P[i:i+128],F)).softmax(-1)
  return g
 H=gallery(A);J=gallery(B)
 def score(raw):
  q=encode(V,(raw.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)[0]
  x=q[1];probes=t.stack([q[0]@T.T,x@T.T,transform(x,A),transform(x,ctrl),transform(x,B)])
  l=90*probes;r=l.softmax(-1);a,b,c,d,e=r.unbind();std_l=l.std(-1);extra=t.cat((std_l,l.argmax(-1).float(),r.amax(-1)))
  return t.cat((t.stack([G@a,G@b,G@c,G@d,H@b,J@e]).flatten(),extra)).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(m=6,sha=CHECKPOINT_SHA,bank=sha(root/f'frozen{k}.pt'),err=err,eig=[float(v.min()),float(v.max())],guard=restrict())),flush=True);out=sys.stdout.buffer
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()
@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 cache=json.loads(Path('cache.json').read_text());assert hashlib.sha256(Path('p.bin').read_bytes()).hexdigest()==cache['p'][0];P=np.memmap('p.bin',mode='r',dtype='<f4').reshape(-1,4,512)[:N,0]
 L=np.load('labels.npz');labs=t.from_numpy(L['p']);idx,y=meta['idx'],L['q'];assert len(labs)==N and [C[j]for j in y]==[paths[i].parent.name for i in idx];cut=200 if k else N
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==cache['sha'];M=info['m']
  aps=[];h=[];detail=[];checks=[];tic=time.time()
  for j,i in enumerate(idx):
   w.stdin.write(b'Q'+pixels(paths[i]).tobytes());w.stdin.flush();r=t.from_numpy(np.frombuffer(w.stdout.read((M*N+15)*4),'<f4').copy());s=r[:-15].reshape(M,N);target=int(y[j]);assert r.isfinite().all();detail.append(r[-15:].reshape(3,5).numpy())
   ref=metrics.evaluate_batch([(row,target)for row in s],labs,200 if k else 0,200);aps.append(ref[:,0].numpy());h.append(ref[:,1].numpy())
   if j%200==0:print('at',j,round(time.time()-tic,1),flush=True)
  w.stdin.close();assert w.wait()==0
 np.savez_compressed(Path(__file__).stem+'.npz',idx=idx,y=y,ap=aps,p=h,detail=detail,info=json.dumps(info),proof=[meta['qsha'],cache['p'][0]],code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
