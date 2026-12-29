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


 ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 assert hashfile(ck)==CHECKPOINT_SHA;w=t.jit.load(str(ck),map_location='cpu').state_dict()
 n=8;mask=t.full((n,n),float('-inf')).triu_(1)
 enc=Transformer(512,12,8,mask);enc.load_state_dict({key[12:]:x for key,x in w.items() if key.startswith('transformer.')});enc=enc.cuda().eval().requires_grad_(False)
 ln=LayerNorm(512);ln.load_state_dict({key[9:]:x for key,x in w.items() if key.startswith('ln_final.')});ln=ln.cuda().eval().requires_grad_(False)
 tok,pos,proj=[w[key].float().cuda()for key in ('token_embedding.weight','positional_embedding','text_projection')]
 def embed(x):
  e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1);return normalize(ln(e)[t.arange(len(x)),x.argmax(-1)]@proj,dim=-1)


 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 import base64
 from experiments.one_sketch.paths import IDBITS,IDSHA
 ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
 assert len(ids)==32875 and hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
 X=t.cat([embed(t.tensor([[49406,320,1125,539,518,int(i),269,49407]for i in chunk],device='cuda'))for chunk in np.array_split(ids,257)])
 assert X.shape==T.shape
 del w,ln,enc,tok,pos,proj
 def read(x):return encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
 G=t.empty(4,N,len(T),device='cuda')
 def score(x):
  v=read(x)[0,[2,0,1]];h=v@T.T
  a=(100*h).softmax(1);b=(90*h).softmax(1)
  return t.cat([z@G[j].T for j,z in enumerate((a,a,b,b))]).cpu().numpy().tobytes()
 read(t.ones(8,224,224,3,dtype=t.uint8));G.zero_();score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(m=12,sha=CHECKPOINT_SHA,guard=restrict())),flush=True);out=sys.stdout.buffer
 for i in range(0,N,8):
  v=read(receive(8*PIXELS));f=v[:,0].contiguous();c=v[:,2].contiguous();r=f@X.T
  for j,a in enumerate((100*(c@X.T),100*r,90*r,90*(f@T.T))):G[j,i:i+8]=a.softmax(1)[:min(8,N-i)]
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()
@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels,Photos
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 photos=sorted(map(Path,data.collect_paths(INPUT,C,'photo')[0]));assert len(photos)==N and len(paths)==meta['nq'];h=hashlib.sha256()
 labs=t.tensor([C.index(x.parent.name)for x in photos]);y=np.array([C.index(x.parent.name)for x in paths]);assert np.array_equal(labs.numpy(),np.load('labels.npz')['p'])
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==meta['model']
  for x in data.threaded_batches(Photos(photos),8,3,False):
   a=x.numpy().tobytes();h.update(a);w.stdin.write(a if len(x)==8 else a*2)
  w.stdin.flush();assert h.hexdigest()==meta['gallery'];print('gallery verified');tic=time.time();vals=[];checks=[];cut=200 if k else N
  for j,path in enumerate(paths):
   w.stdin.write(b'1'+pixels(path).tobytes());w.stdin.flush();r=t.from_numpy(np.frombuffer(w.stdout.read(N*4*12),'<f4').copy().reshape(12,N));assert r.isfinite().all() and r.min()>=0 and r.max()<1.0001
   top=((r+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==int(y[j])).float();ap=((hit.cumsum(1)/t.arange(1,cut+1))*hit).sum(1)/hit.sum(1).clamp(min=1)
   if j%512==0 or j+1==len(paths):
    a=metrics.evaluate_batch([(row,int(y[j])) for row in r],labs,200 if k else 0,200 if k else 100)[:,0];checks.append(float(abs(a-ap).max()));assert max(checks)<2e-5;print(j+1,round(time.time()-tic,1),flush=True)
   vals.append(ap.numpy())
  w.stdin.close();assert w.wait(timeout=45)==0
 np.savez_compressed('p865b.npz',ap=vals,y=y,classes=C,checks=checks,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gallery=h.hexdigest(),model=info['sha'],guard=str(info['guard']));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
