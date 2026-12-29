import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)

r=R[k::2];g=G[k::2];u=R[1-k::2]

a=u.mean((0,1,2));b=G[1-k::2].mean((0,1));v=b-a;z=(a+b)*.5
e=t.nn.functional.normalize(v,dim=0)
# Oracle contrasts on the held-out half of reference classes only. Same gallery for both experiments per target fold.
X=G.flatten(0,1);unit=t.arange(1328,device='cuda')//16
cx=G.mean(1,keepdim=True).expand_as(G).flatten(0,1);cr=r.mean((1,2));J=np.arange(k,83,2)
def split(x,m,c):
 y=x+z-m
 return [x,y,y-((x-m)@e)[...,None]*e,y-((x-c)@e)[...,None]*e,y-((c-m)@e)[...,None]*e]
raw=split(X,b,cx);assert (raw[1]+raw[2]-raw[3]-raw[4]).abs().max()<1e-6
H=[post(t0) for t0 in raw];vals=[]
for j,label in enumerate(J):
 for i,q in enumerate(r[j].flatten(0,1)):
  al=split(q,a,cr[j]);s=t.stack([p@post(w) for p,w in zip(H,al)])
  order=((s.cpu()+1)*.5).topk(1328).indices
  def ap(o):
   h=(o//16==int(label)).float();return (h*h.cumsum(1)/t.arange(1,o.shape[1]+1)).sum(1)/h.sum(1)
  vals.append(t.stack([ap(order),ap(order[order!=16*label+i//2].reshape(5,-1))]).numpy())
np.savez_compressed('d642.npz',v=np.array(vals).reshape(-1,32,2,5),ids=J);print('done')
