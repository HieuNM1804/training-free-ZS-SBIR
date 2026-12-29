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

def context(u,B):
 p=u.exp();d=(B*B).sum(1);return ((p@B)@B.T-p*d)/(1-p).clamp_min(1e-7)
def margin(u):return u-u.topk(32).values[...,-1:]
def moments(U,C,off):
 Y=U.roll(off,1).flip(2);m=margin(U);z=margin(Y);d=Y-U
 avg=lambda t0:t0.mean((0,1,2));M,F,Z,D=map(avg,(m,C,z,d));m=m-M;f=C-F;z=z-Z;d=d-D
 proj=lambda x,q:avg(x*q)/avg(q*q).clamp_min(1e-15)
 h=proj(f,m);f=f-h*m;r=proj(z,m);s=proj(z,f);a=proj(d,m);b=proj(d,f);e=z-r*m-s*f;sd=avg(e*e).sqrt().clamp_min(1e-6);cross=avg(e*d)/sd
 return M,F,Z,D,h,r,s,a,b,sd,cross
def impute(u,c,g):
 M,F,Z,D,h,r,s,a,b,sd,cross=g;m=margin(u);x=m-M;v=c-F-h*x;t0=(Z+r*x+s*v)/sd;prob=.5*t.erfc(-t0/2**.5);mu=prob*(D+a*x+b*v)+cross*(-.5*t0*t0).exp()/2.506628274631
 return (u+(m<0)*mu).softmax(-1),prob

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
  assert sha(Path('ref.bin'))==cache['ref'][0];ref=t.from_numpy(np.memmap('ref.bin',mode='c',dtype='<f4').reshape(-1,4,512)[:,1].copy()).cuda().reshape(83,16,2,512)
  B=T-T.mean(0);U=(90*(ref@T.T)).log_softmax(-1);A=moments(U,context(U,B),0);F=moments(U,t.zeros_like(U),0);del U,ref
  for i,(c,qs,vs) in enumerate(bucket):
   for k0 in (0,1):
    q,r=qs[k0],qs[1-k0];J=r.topk(32).indices;O=q.topk(32).indices;J=J[~t.isin(J,O)];u=q.log();assert u.isfinite().all();x=context(u,B);rows=[vs[k0]];sizes=[]
    def copy(idx):
     p=q.clone();p[idx]=r[idx];return (G@p).cpu()
    rows.append(copy(J))
    hits=[]
    for prob in [impute(u,x,A)[1],u.clone()]:
     prob[O]=-1e9;L=prob.topk(32).indices;L=L[t.isin(L,J)];sizes.append(len(L));rows.append(copy(L));hits.append(L)
    n=min(sizes);matched=[v[:n][r[v[:n]].argsort(descending=True,stable=True)]for v in hits];rows.extend(copy(v)for v in matched)
    delta=[r[v]-q[v] for v in matched];avg=(delta[0].clamp_min(0)+delta[1].clamp_min(0))*.5;assert (avg>=0).all()
    for v in matched:
     tmp=q.clone();tmp[v]+=avg;assert (tmp>=0).all() and abs(float((tmp-q).double().sum())-float(avg.double().sum()))<2e-6;rows.append((G@tmp).cpu())
    sizes.extend([float(d.sum()) for d in delta]);sizes.extend([int(t.isin(matched[0],matched[1]).sum()),float(avg.abs().sum()),int((avg<0).sum())])
    val=metrics.evaluate_batch([(row,c)for row in rows],labels,200 if k else 0,200);records.append([*val[:,0].tolist(),len(J),*sizes]);check.append(float((vs[k0]-(G@q).cpu()).abs().max()))
   if i%100==99:print(i+1,flush=True)
 np.savez_compressed('p836b.npz',ids=[i for _,_,i in pairs],src=[s for _,s,_ in pairs],y=[c for c,_,_ in pairs],detail=records,checks=check,proof=[meta['qsha'],meta['psha'],cache['p'][0]],info=json.dumps(info),code=sha(Path(__file__)));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
