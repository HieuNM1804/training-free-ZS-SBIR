I=[371, 469, 587]
arr=[[49406, 320, 3610, 539, 320, 23565, 269, 518, 3329, 791, 320, 25789, 36498, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 23565, 753, 46519, 4902, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 23565, 791, 1538, 21138, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 23565, 533, 320, 3329, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 3329, 791, 320, 25789, 36498, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 23565, 753, 46519, 4902, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 23565, 791, 1538, 21138, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 23565, 533, 320, 3329, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 791, 320, 19873, 6648, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 6880, 1070, 9568, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 791, 1237, 2408, 612, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 533, 320, 4246, 664, 2058, 269, 49407, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 791, 320, 19873, 6648, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 6880, 1070, 9568, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 791, 1237, 2408, 612, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 533, 320, 4246, 664, 2058, 269, 49407, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 791, 320, 3999, 6481, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 3243, 530, 1395, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 791, 3313, 1072, 542, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 533, 550, 2516, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 791, 320, 3999, 6481, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 3243, 530, 1395, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 791, 3313, 1072, 542, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 533, 550, 2516, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0]]
from pathlib import Path
import sys, numpy as np,torch as t,hashlib,json,subprocess as sp,time
from experiments.one_sketch.worker import receive,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD
from experiments.one_sketch.abd import encode
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
@t.inference_mode()
def worker():
 from pathlib import Path
 import numpy as np, torch as t, sys, hashlib,json,time
 from torch.nn.functional import normalize
 from experiments.one_sketch.visual import Transformer,LayerNorm
 from experiments.one_sketch.worker import CHECKPOINT_SHA,restrict
 from tf_sbir import metrics
 t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
 k=int(sys.argv[1]);root=Path(__file__).resolve().parent;N=int(sys.argv[3])
 assert hashlib.sha256((root/'ids717.npz').read_bytes()).hexdigest()=='45ad30e12aaf64a31b0f76a27bc04286871f4df26144211d2958a4cd409987e0'
 D=np.load(root/'ids717.npz');tokens=t.from_numpy(D['ids'].astype('i8')).cuda();assert tokens.shape[:2]==(18,601)
 ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 assert hashfile(ck)==CHECKPOINT_SHA;w=t.jit.load(str(ck),map_location='cpu').state_dict()
 n=tokens.shape[-1];mask=t.full((n,n),float('-inf')).triu_(1)
 enc=Transformer(512,12,8,mask);enc.load_state_dict({key[12:]:x for key,x in w.items() if key.startswith('transformer.')});enc=enc.cuda().eval().requires_grad_(False)
 ln=LayerNorm(512);ln.load_state_dict({key[9:]:x for key,x in w.items() if key.startswith('ln_final.')});ln=ln.cuda().eval().requires_grad_(False)
 tok,pos,proj=[w[key].float().cuda()for key in ('token_embedding.weight','positional_embedding','text_projection')]
 def embed(x):
  e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1);return normalize(ln(e)[t.arange(len(x)),x.argmax(-1)]@proj,dim=-1)
 B={key:t.cat([embed(x)for x in ids.split(128)]) for key,ids in zip(D['keys'],tokens)}
 assert all(v.isfinite().all()for v in B.values())
 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 X=embed(t.tensor(arr,device='cuda')).view(3,2,4,512)
 U=t.stack([B['0short'],B['6short']]);R=[U]
 for i,wid in enumerate(I):
  for h in (0,1):
   for j in range(4):
    a=U.clone();a[h,wid]=X[i,h,j];R.append(a)
 R=t.stack(R);m=len(R);del w,ln,enc,tok,pos,proj
 buf=sys.stdin.buffer.read(N*512*4);P=t.from_numpy(np.frombuffer(buf,'<f4').copy().reshape(N,512)).cuda()
 G=t.stack([(90*(P@r[1].T)).softmax(-1)for r in R]);assert G.isfinite().all()
 def score(x):
  q=encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)[0,1]
  prob=(90*(R[:,0]@q)).softmax(-1);s=t.bmm(G,prob.unsqueeze(-1)).squeeze(-1)
  return t.cat((s,prob),1)[[0,1 if k==0 else 19]].contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));ph=G[0,:,I[0 if k==0 else 2]].contiguous().cpu().numpy().tobytes();print(json.dumps(dict(m=m,sha=CHECKPOINT_SHA,guard=restrict())),flush=True);out=sys.stdout.buffer;out.write(ph);out.flush()
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()
@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 cache=json.loads(Path('cache.json').read_text());assert hashlib.sha256(Path('p.bin').read_bytes()).hexdigest()==cache['p'][0];P=np.memmap('p.bin',mode='r',dtype='<f4').reshape(-1,4,512)[:N,0]
 f=np.load('rows852.npz');L=np.load('labels.npz');labs=t.from_numpy(L['p']);assert len(labs)==N;
 def src(i):return paths[i].parent.name,paths[i].stem.rsplit('-',1)[0]
 groups={src(j):i for i,j in enumerate(f['idx'])};omit=set(f['idx']);assert len(groups)==len(omit)
 names=[('parrot','chicken'),('window','door')][k];idx=[i for i,p in enumerate(paths) if p.parent.name in names];u={v:j for j,v in enumerate(sorted(set(map(src,idx))))};grp=np.array([u[src(i)] for i in idx]);y=np.array([C.index(paths[i].parent.name) for i in idx]);cut=200 if k else N
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==cache['sha'];M=2;g=np.frombuffer(w.stdout.read(N*4),'<f4').astype(float);ss=[];p=[];tic=time.time()
  for j,i in enumerate(idx):
   w.stdin.write(b'Q'+pixels(paths[i]).tobytes());w.stdin.flush();r=np.frombuffer(w.stdout.read(M*(N+601)*4),'<f4').reshape(M,N+601);ss.append(r[:,:N]);p.append(r[:,N+I[0 if k==0 else 2]])
   if j%250==0:print(j,round(time.time()-tic,2),flush=True)
  w.stdin.close();assert w.wait()==0
 p=np.stack(p).astype(float);d=np.diff(np.log(p)-np.log1p(-p),axis=1).ravel();b=np.zeros_like(d)
 for side in (0,1):
  b[grp%2==side]=np.mean([d[(grp%2!=side)&(y==c)].mean()for c in np.unique(y)])
 aps=[];err=[]
 for j,r in enumerate(ss):
  def at(x):
   t0=np.exp(x)-1;v=p[j,0]*t0;return (r[0].astype(float)+v*g)/(1+v)
  err.append(abs(at(d[j])-r[1]).max());rows=[*r,at(b[j]),at(d[j]-b[j]),at(d[j])];s=t.tensor(np.stack(rows),dtype=t.float32);aps.append(metrics.evaluate_batch([(row,int(y[j])) for row in s],labs,200 if k else 0,200)[:,0].numpy())
 np.savez_compressed('p860.npz',grp=grp,idx=idx,y=y,b=b,d=d,ap=aps,err=err,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
