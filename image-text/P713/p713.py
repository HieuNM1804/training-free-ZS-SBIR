import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path("/kaggle/working/abd630");base=root/str(k);cache=json.loads((base/'cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=base/(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)

I=np.arange(k,83,2);D=post(G.flatten(0,1)).double();V=post(R[k::2].reshape(-1,512)).double();X=V.reshape(len(I),16,2,-1);Y=X.flip(2)
raw=V@D.T;assert raw.min()>0
L=t.arange(1328,device='cuda');src=t.as_tensor(I,device='cuda').repeat_interleave(32)*16+t.arange(32,device='cuda').repeat(len(I))//2

def local(h,key):
 d=Path.cwd().parent/str(h);p=d/(key+'.bin');m=json.loads((d/'cache.json').read_text());assert m['sha']==cache['sha'] and hashlib.sha256(p.read_bytes()).hexdigest()==m[key][0]
 return t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,2,49,768)).cuda()
B=t.empty(83,16,2,49,768,device='cuda')
for j in range(2):B[j::2]=local(j,'photo').reshape(-1,16,2,49,768)
B=B.flatten(0,1);F=local(k,'ref');assert len(F)==len(src)
print('cache',len(B),len(F))
o=raw.argsort(1,descending=True);hit=(o//16==src[:,None]//16).double();ap=(hit*hit.cumsum(1)/(L+1)).sum(1)/16
order=o[:,:50];a,b=order[:,:-1],order[:,1:];good=a//16==src[:,None]//16
q,j=t.where((good!=(b//16==src[:,None]//16))&(a!=src[:,None])&(b!=src[:,None]))
g=good[q,j];p=t.where(g,a[q,j],b[q,j]);n=t.where(g,b[q,j],a[q,j]);gap=abs(raw[q,p].log()-raw[q,n].log())
l=t.arange(49,device='cuda');u=t.cat([l[l%7!=6],l[:42]]);v=t.cat([l[l%7!=6]+1,l[:42]+7]);w=t.randperm(49,device='cuda');cos=t.nn.functional.cosine_similarity
def local_scores(x,y):
 m=x@y.transpose(1,2)*768**.5;z=m.softmax(2)@y;h=m.transpose(1,2).softmax(2)@x
 def edge(x,z,u,v):return cos(x[:,u]-x[:,v],z[:,u]-z[:,v],dim=2).mean(1)
 return t.stack([edge(x,z,u,v),edge(x,z,w[u],w[v]),cos(x.mean(1),y.mean(1),dim=1),edge(y,h,u,v)],1)

assert len(u)==84 and len(q)>0 and (p!=src[q]).all() and (n//16!=src[q,None].reshape(-1)//16).all()
assert max((B.norm(dim=3)-1).abs().max(),(F.norm(dim=3)-1).abs().max())<1e-5
D0=[];repeat=[]
for layer in (0,1):
 rows=[]
 for idx in t.arange(len(q),device='cuda').split(96):
  x=F[q[idx],layer];h=local_scores(x,B[p[idx],layer]);l0=local_scores(x,B[n[idx],layer]);rows.append(h-l0)
  if len(rows)==1:
   val=local_scores(x[:1],B[p[idx[:1]],layer]);repeat.append(abs(val-h[:1]).max().item())
 D0.append(t.cat(rows))
diff=t.stack(D0,1);assert t.isfinite(diff).all() and max(repeat)<2.e-5
ordinal=hit.cumsum(1)[q,j+1].long();rr=j+1
assert ((ordinal>=1)&(ordinal<=16)).all()
np.savez_compressed('p713.npz',ids=I,ap=ap.cpu().numpy(),q=q.short().cpu().numpy(),r=rr.byte().cpu().numpy(),l=ordinal.byte().cpu().numpy(),order=g.cpu().numpy(),gap=gap.float().cpu().numpy(),win=diff.sign().to(t.int8).cpu().numpy(),rep=repeat);print('done',len(q),repeat)
