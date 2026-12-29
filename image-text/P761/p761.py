import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
# No development examples used after reference cache validation.
P=P[N:];R=load('ref');assert len(P)==1328 and len(R)==2656
cl=t.arange(1328)//16;device='cuda';u=t.arange(32,device=device);i=u//2;j=t.arange(16,device=device)
mask=i[:,None]!=j;off=~t.eye(16,device=device,dtype=t.bool);sw=u^1

def replace(e):
 # Different original sources for all resampled roles. Averaging over two slots is exact.
 x=e.reshape(16,2,16,-1).mean(1);row=x.sum(1);col=x.sum(0);sub=t.arange(16,device=device)
 both=(row.sum(0)-(row+col)[:,None]-(row+col)[None]+x+x.transpose(0,1))/(14*13)
 return [e,(col[None]-x)[i]/14,(e.sum(1,keepdim=True)-e)/14,both[i]]
def audit(e,r,h):
 for a,b in [(0,1),(21,2),(31,10)]:
  q=a//2;free=[j for j in range(16) if j not in (q,b)];fq=[j for j in range(32) if j//2 in free]
  xx=[e[a,b],e[fq,b].mean(0),e[a,free].mean(0),t.stack([e[x,j]for x in fq for j in free if x//2!=j]).mean(0)]
  for l,row in enumerate(xx):
   h.append((row-r[l][a,b]).abs().max());h.append(((row[:16].sum()-row[2])/15-r[l+4][a,b,2]).abs())
def pieces(Y,c,h):
 ids=16*c+j;f=Y.cuda();good=f[:,ids];bad=(f[:,None,:]>good[:,:,None])&(cl.cuda()!=c)[None,None]
 rank=Y.topk(1328).indices.argsort(1)[:,16*c:16*c+16]+1
 ap=(t.arange(1,17)/rank.sort(1).values).mean(1)
 weight=1/(16*rank.cuda().double());raw=bad.double()*weight[:,:,None];source=raw[u,i].sum(-1);rest=raw*mask[:,:,None];strict=rest.sum((1,2));tie=1-ap.double().cuda()-strict-source
 e=bad.double()*mask[:,:,None];r=replace(e);r.extend([(x.reshape(32,16,83,16).sum(-1,keepdim=True)-x.reshape(32,16,83,16)).reshape_as(x)/15 for x in r[:]])
 if c==0:audit(e,r,h)
 z=t.stack([(rest*x).sum((1,2)) for x in r]);z2=t.stack([(rest*x[sw]).sum((1,2)) for x in r[::2]])
 factors=[]
 for bit in (1,2,4):
  factors.append(sum((z[l]-z[l+bit])*(1/3 if l in [0,7-bit] else 1/6)for l in range(8) if not l&bit))
 draw=sum((z[2*l]-z2[l])*(1/3 if l in [0,3] else 1/6)for l in range(4));q,p,n=factors
 assert (draw+(q-draw)+p+n+z[-1]-strict).abs().max()<1e-8
 return t.stack([ap.double().cuda(),tie,source,strict,draw,q-draw,p,n,z[-1],draw-p-n,z2[0]-z[1],z[0]-z2[0],p+n-q]).cpu().numpy()
D=post(P[:,0]);out=[];errors=[];check=[]
for a in range(2*k,2*k+2):
 Y=t.stack([post(x[a])@D.T if a<2 else x[a]@P[:,a].T for x in R]).cpu()
 kd=metrics.evaluate_batch([(row,j//32)for j,row in enumerate(Y)],cl,0,200)
 Y=((Y+1)*.5).clamp(t.finfo(Y.dtype).eps,1);r=np.stack([pieces(y,c,check)for c,y in enumerate(Y.split(32))]);errors.append(abs(r[:,0].ravel()-kd[:,0].numpy()).max());out.append(r.mean(-1));print(a,out[-1].mean(0),flush=True)
err=t.stack(check).max().item();assert err<1e-8 and max(errors)<1e-5
np.savez_compressed('p761.npz',v=out,err=err,checks=errors,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),hashes=[cache['sha'],cache['refsha'],cache['ref'][0],cache['p'][0]]);print('done')
