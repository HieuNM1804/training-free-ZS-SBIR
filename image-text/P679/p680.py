import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)

R=R.double();G=G.double();X=R[1-k::2];Y=G[1-k::2];am=X.mean((0,1,2));pm=Y.mean((0,1));X=X-am;Y=Y-pm
U,V=X.unbind(2);H=(U+V)/2-Y;E=(U-V)/2
outer=lambda a:a.flatten(0,1).T@a.flatten(0,1)/a.size(0)/16
M=outer(H)-outer(E);W=outer(E)*2
A,B=(R[k::2]-am).unbind(2);P=G[k::2]-pm
other=lambda x:(x.sum(1,keepdim=True)-x)/15
norm=lambda x:t.nn.functional.normalize(x,dim=-1)
def ip(x,y):return (x*y).sum(-1).mean(-1)
def scalar(a,b,p):
 d=a-p;f=b-p
 return t.stack([ip(norm(d),norm(f)),sum(ip(norm(d),norm(b.roll(i,1)-p))for i in range(1,16))/15,ip(norm(d),other(norm(f))),sum(ip(norm(a-p.roll(i,1)),norm(b-p.roll(i,1)))for i in range(1,16))/15],1)

T=T.double();T-=T.mean(0);C=T.T@T;C/=C.diag().mean()
S=(A+B)/2;D=(U+V)/2;cols=[]
for X in (Y,other(Y),Y-other(Y)):
 L=D.flatten(0,1).T@X.flatten(0,1)/X.size(0)/16;K=L-L.T
 for M in [K,(K@C+C@K)*.5]:
  assert (M+M.T).abs().max()<1e-9
  total=ip(S@M,P);within=ip(S@M,P-other(P));cat=ip(S@M,other(P)-(P.mean((0,1))*len(P)-P.mean(1,keepdim=True))/(len(P)-1))
  cols.append(t.stack([total,within,cat],1))
np.savez_compressed('p680.npz',v=t.stack(cols,1).cpu().numpy(),ids=np.arange(k,83,2));print('done')
