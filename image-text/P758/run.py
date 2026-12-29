from pathlib import Path
import sys, numpy as np,torch as t,hashlib,json,subprocess as sp,time
from experiments.one_sketch.worker import receive,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD
from experiments.one_sketch.abd import encode
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
@t.inference_mode()
def worker():
# ENCODE
 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 X=embed(t.tensor(arr,device='cuda')).view(8,2,5,512)
 U=t.stack([B['0short'],B['6short']]);L=t.stack([B['0specific'],B['6specific']]);assert (X[:,:,0]-U[:,I].transpose(0,1)).abs().max()<1e-5 and (X[:,:,1]-L[:,I].transpose(0,1)).abs().max()<1e-5
 def change(m,base=U):
  r=base.clone()
  for j,c in m.items():
   if not c:continue
   for h in (0,1):
    if (c-1)%3 in (2,h):r[h,I[j]]=X[j,h,2+(c-1)//3]
  return r
 R=[U,L];pairs=[]
 for j,i in enumerate(I):
  a=U.clone();a[:,i]=L[:,i];b=L.clone();b[:,i]=U[:,i];R.extend([a,b]);pairs.extend([j,j])
  if choices is None:R.extend([change({j:c})for c in range(1,7)]);pairs.extend([j]*6)
  else:
   c=choices[j];R.extend([change({j:c}),change({j:7+(c-1)%3 if c else 0})]);pairs.extend([j]*2)
 if choices is not None:
  for j,rivals in [(4,[164,571,114]),(5,[546,425,354])]:
   for group in [[rivals[0]],[rivals[1]],[rivals[2]],rivals]:
    a=L.clone();i=[I[j]]+group;a[:,i]=U[:,i];R.append(a)
 if choices is not None:R.extend([change(dict(enumerate(choices))),change({j:7+(c-1)%3 if c else 0 for j,c in enumerate(choices)})]);pairs.extend([0,0])
 R=t.stack(R);m=len(R);del w,ln,enc,tok,pos,proj
 buf=sys.stdin.buffer.read(N*512*4);P=t.from_numpy(np.frombuffer(buf,'<f4').copy().reshape(N,512)).cuda()
 G=t.stack([(90*(P@r[1].T)).softmax(-1)for r in R]);assert G.isfinite().all()
 def score(x):
  q=encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)[0,1]
  prob=(90*(R[:,0]@q)).softmax(-1);s=t.bmm(G,prob.unsqueeze(-1)).squeeze(-1)
  return t.cat((s,prob),1).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));ph=G.argmax(-1).short().cpu().numpy().tobytes();print(json.dumps(dict(m=m,sha=CHECKPOINT_SHA,guard=restrict())),flush=True);out=sys.stdout.buffer;out.write(ph);out.flush()
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()
@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 cache=json.loads(Path('cache.json').read_text());assert hashlib.sha256(Path('p.bin').read_bytes()).hexdigest()==cache['p'][0];P=np.memmap('p.bin',mode='r',dtype='<f4').reshape(-1,4,512)[:N,0]
 f=np.load('fresh.npz');L=np.load('labels.npz');labs=t.from_numpy(L['p']);assert len(labs)==N;idx,y=(meta['idx'],L['q']) if choices is None else (f['idx'],f['y']);assert [C[j]for j in y]==[paths[i].parent.name for i in idx];cut=200 if k else N
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  w.stdin.write(P.tobytes());w.stdin.flush();info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==cache['sha'];M=info['m'];ph=np.frombuffer(w.stdout.read(M*N*2),'<i2').reshape(M,N)
  pc=np.stack([np.stack([(ph[:,L['p']==j]==i).sum(1)for i in I]) for j in range(len(C))]);aps=[];h=[];pr=[];top=[];detail=[];checks=[];rnk=t.arange(1,cut+1);tic=time.time()
  for j,i in enumerate(idx):
   w.stdin.write(b'Q'+pixels(paths[i]).tobytes());w.stdin.flush();r=t.from_numpy(np.frombuffer(w.stdout.read(M*(N+601)*4),'<f4').copy().reshape(M,N+601));s=r[:,:N];a=r[:,N:];target=int(y[j]);assert r.isfinite().all()
   hit=(labs[((1+s)*.5).clamp(t.finfo(t.float32).eps,1).topk(cut).indices]==target).float();ap=(hit*hit.cumsum(1)/rnk).sum(1)/hit.sum(1).clamp_min(1);aps.append(ap.numpy());h.append(hit[:,:200].sum(1).numpy());pr.append(a[:,I].numpy());top.append(a.argmax(1).numpy())
   if choices is not None:
    # Once rankings are fixed, collect margins and exact ranks for posthoc diagnosis.
    sel=[0,1]+[2+b*4+l for b in range(8)for l in range(4)]+[M-2,M-1];candidates=a[sel];ar=t.arange(len(sel));ix=t.tensor([I[0],I[0]]+[I[b]for b in range(8)for l in range(4)]+[I[0],I[0]])
    if C[target].replace('_',' ') in ('horse','parrot','harp','snail','window','skyscraper','helicopter','dolphin'):
     ii=I[('horse','parrot','harp','snail','window','skyscraper','helicopter','dolphin').index(C[target].replace('_',' '))];ix[:2]=ii;ix[-2:]=ii
    values=candidates[ar,ix];ranks=1+(candidates>values[:,None]).sum(1);candidates[ar,ix]=0;negative,who=candidates.max(1)
    detail.append(t.stack([ranks,values,negative,who],1).numpy())
   if j in (0,len(y)-1):
    ref=metrics.evaluate_batch([(row,target)for row in s],labs,200 if k else 0,200);checks.append(float((ref[:,0]-ap).abs().max()));assert checks[-1]<.00005
   if j%250==0:print('at',j,round(time.time()-tic,1),flush=True)
  w.stdin.close();assert w.wait()==0
 name=Path(__file__).stem;np.savez_compressed(name+'.npz',idx=idx,y=y,ap=aps,detail=detail,hits=np.array(h,dtype='u1'),prob=np.array(pr,dtype='f4')[:,[0,1]+[2+i*(4 if choices else 8)+j for i in range(8)for j in range(4)],:].mean(axis=0),top=np.array(top,dtype='u2'),pc=pc.astype('i4'),model=cache['sha'],words=I,classes=C,checks=checks,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()
