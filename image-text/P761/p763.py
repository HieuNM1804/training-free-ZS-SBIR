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
def pieces(Y,c,h,common=None):
 ids=16*c+j;f=Y.cuda();good=f[:,ids];bad=(f[:,None,:]>good[:,:,None])&(cl.cuda()!=c)[None,None]
 rank=Y.topk(1328).indices.argsort(1)[:,16*c:16*c+16]+1
 ap=(t.arange(1,17)/rank.sort(1).values).mean(1)
 weight=1/(16*rank.cuda().double());raw=bad.double()*weight[:,:,None];source=raw[u,i].sum(-1);rest=raw*mask[:,:,None];rest=rest if common is None else common;strict=rest.sum((1,2));tie=1-ap.double().cuda()-strict-source
 e=bad.double()*mask[:,:,None];r=replace(e);r.extend([(x.reshape(32,16,83,16).sum(-1,keepdim=True)-x.reshape(32,16,83,16)).reshape_as(x)/15 for x in r[:]])
 if c==0:audit(e,r,h)
 z=t.stack([(rest*x).sum((1,2)) for x in r]);z2=t.stack([(rest*x[sw]).sum((1,2)) for x in r[::2]])
 factors=[]
 for bit in (1,2,4):
  factors.append(sum((z[l]-z[l+bit])*(1/3 if l in [0,7-bit] else 1/6)for l in range(8) if not l&bit))
 draw=sum((z[2*l]-z2[l])*(1/3 if l in [0,3] else 1/6)for l in range(4));q,p,n=factors
 assert (draw+(q-draw)+p+n+z[-1]-z[0]).abs().max()<1e-8
 return t.stack([ap.double().cuda(),tie,source,strict,draw,q-draw,p,n,z[-1],draw-p-n,z2[0]-z[1],z[0]-z2[0],p+n-q,z[0]-z[2],z[0]-z[4],z[0]-z[6],z[6]-z2[0]]).cpu().numpy()

Y0=90*(P[:,0]@T.T);D=Y0.softmax(-1);Y0=Y0-Y0.mean(1,keepdim=True);out=[];errors=[];check=[];ids=[];counts=[]
for c in range(k,83,2):
 Z=R[32*c:32*c+32];YS=[];E=[];weights=[];K=[]
 for a in range(4):
  Y=t.stack([post(x[a%2])@D.T if a<2 else x[a%2]@P[:,0].T for x in Z]).cpu()
  K.append(metrics.evaluate_batch([(row,c)for row in Y],cl,0,200)[:,0]);Y=((Y+1)*.5).clamp(t.finfo(Y.dtype).eps,1);YS.append(Y);f=Y.cuda()
  E.append((f[:,None,:]>f[:,16*c+j][:,:,None])&(cl.cuda()!=c)[None,None]&mask[:,:,None]);rank=Y.topk(1328).indices.argsort(1)[:,16*c:16*c+16]+1
  weights.append(1/(16*rank.cuda().double()))
 allbad=t.stack(E).all(0);counts.append(int(allbad.sum()));common=allbad*t.stack(weights).mean(0)[:,:,None];rows=[]
 for a in (0,1):
  B=[]
  for x in Z:
   L=90*(x[a]@T.T);A=L.softmax(0);L=L-L.mean();B.append(t.stack([L@Y0.T,A@Y0.T,L@D.T,A@D.T]))
  for y in t.stack(B).transpose(0,1).cpu():
   # For intermediate rankings record all old errors that still occur before substitutions.
   good=y[:,c*16:c*16+16];alive=((y[:,None,:]>good[:,:,None]).cuda()*common).sum((1,2))
   z=pieces(y,c,check,common);z[0]=alive.cpu().numpy();z[1:3]=0;rows.append(np.stack([z,z]).mean(-1))
 for a,y in enumerate(YS):
  x=pieces(y,c,check);errors.append(abs(x[0]-K[a].numpy()).max());z=pieces(y,c,check,common);z[0:3]=0;rows.append(np.stack([x,z]).mean(-1))
 out.append(rows);ids.append(c)
err=t.stack(check).max().item() if check else 0.;assert err<1e-8 and max(errors)<1e-5
np.savez_compressed('p763.npz',v=out,err=err,checks=errors,counts=counts,ids=ids,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),hashes=[cache['sha'],cache['refsha'],cache['ref'][0],cache['p'][0]]);print('done')
