I=[371, 469, 587]
arr=[[49406, 320, 3610, 539, 320, 23565, 269, 518, 3329, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 3329, 791, 320, 25789, 36498, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 23565, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 23565, 791, 320, 25789, 36498, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 3329, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 3329, 791, 320, 25789, 36498, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 23565, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 23565, 791, 320, 25789, 36498, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 4668, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 4668, 791, 320, 19873, 6648, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 791, 320, 19873, 6648, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 4668, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 4668, 791, 320, 19873, 6648, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 791, 320, 19873, 6648, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 2516, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 2516, 791, 320, 3999, 6481, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 791, 320, 3999, 6481, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 2516, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 2516, 791, 320, 3999, 6481, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 533, 518, 2623, 10300, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 791, 320, 3999, 6481, 269, 49407, 0, 0, 0, 0, 0, 0, 0]]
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
  def probs(n):return (90*(R[:n,0]@q)).softmax(-1)
  def calc(p,n):
   w=p[:n] if len(p)>=n else t.cat([p,p[:1].expand(n-len(p),-1)])
   return t.cat((t.bmm(G[:n],w.unsqueeze(-1)).squeeze(-1)[0],w[0]))
  a=probs(9);b=probs(25)
  return t.stack([calc(a,9),calc(b,25),calc(a,25),calc(b,9)]).cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));m=4;ph=G[:4].argmax(-1).short().cpu().numpy().tobytes();print(json.dumps(dict(m=m,sha=CHECKPOINT_SHA,guard=restrict())),flush=True);out=sys.stdout.buffer;out.write(ph);out.flush()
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
 idx=[i for i in range(len(paths)) if src(i) in groups and i not in omit];grp=[groups[src(i)] for i in idx];y=f['y'][grp];assert len(idx)==[7023,6374][k] and not set(idx).intersection(meta['idx']);assert [C[j]for j in y]==[paths[i].parent.name for i in idx];cut=200 if k else N
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==cache['sha'];M=info['m'];ph=np.frombuffer(w.stdout.read(M*N*2),'<i2').reshape(M,N)
  pc=np.stack([np.stack([(ph[:,L['p']==j]==i).sum(1)for i in I]) for j in range(len(C))]);aps=[];h=[];pr=[];top=[];detail=[];checks=[];rnk=t.arange(1,cut+1);tic=time.time()
  for j,i in enumerate(idx):
   w.stdin.write(b'Q'+pixels(paths[i]).tobytes());w.stdin.flush();r=t.from_numpy(np.frombuffer(w.stdout.read(M*(N+601)*4),'<f4').copy().reshape(M,N+601));s=r[:,:N];a=r[:,N:];target=int(y[j]);assert r.isfinite().all()
   hit=(labs[((1+s)*.5).clamp(t.finfo(t.float32).eps,1).topk(cut).indices]==target).float();ap=(hit*hit.cumsum(1)/rnk).sum(1)/hit.sum(1).clamp_min(1);aps.append(ap.numpy());h.append(hit[:,:200].sum(1).numpy());pr.append(a[:,I].numpy());top.append(a.argmax(1).numpy())
   if j in (0,len(y)-1):
    ref=metrics.evaluate_batch([(row,target)for row in s],labs,200 if k else 0,200);checks.append(float((ref[:,0]-ap).abs().max()));assert checks[-1]<.00005
   if j%250==0:print('at',j,round(time.time()-tic,1),flush=True)
  w.stdin.close();assert w.wait()==0
 name=Path(__file__).stem;np.savez_compressed(name+'.npz',idx=idx,grp=grp,y=y,ap=aps,detail=detail,hits=np.array(h,dtype='u1'),prob=np.array(pr,dtype='f4'),top=np.array(top,dtype='u2'),pc=pc.astype('i4'),model=cache['sha'],words=I,classes=C,checks=checks,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
