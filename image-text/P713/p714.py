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

old=np.load('p713.npz');assert np.array_equal(q.cpu(),old['q']) and np.array_equal(g.cpu(),old['order']) and np.array_equal(j.cpu()+1,old['r'])
rot=t.linalg.qr(t.randn(768,768,device='cuda',dtype=t.double)).Q.float()
assert (rot.T@rot-t.eye(768,device='cuda')).abs().max()<2e-6
norm=lambda x:t.nn.functional.normalize(x,dim=-1)
def measure(x,y):
 scores=[];counts=[];errs=[]
 for i in (0,1):
  m=x[:,i]@y[:,i].transpose(1,2)*384**.5;a=m.softmax(2);z=a@y[:,i];h=a@y[:,1-i]
  kl=((a[:,u]-a[:,v])*(m[:,u]-m[:,v])).sum(2)
  dot=((x[:,i,u]-x[:,i,v])*(z[:,u]-z[:,v])).sum(2)*384**.5
  errs.append((kl-dot).abs().max())
  def edge(x,z,u,v):return cos(x[:,u]-x[:,v],z[:,u]-z[:,v],dim=2)
  c=t.stack([edge(x[:,i],z,u,v),edge(x[:,1-i],h,u,v),edge(x[:,1-i],h,w[u],w[v]),edge(x[:,i],z,w[u],w[v])],2)
  scores.append(c.mean(1));counts.append((c<0).sum(1))
 return (scores[0]+scores[1])/2,counts[0]+counts[1],t.stack(errs).max()
rows=[];summary=[];errors=[]
for layer in (0,1):
 def transform(a):return norm((a[:,layer]@rot).view(-1,49,2,384).transpose(1,2))
 x=transform(F);y0=transform(B);out=[];total=[]
 for ix in t.arange(len(q),device='cuda').split(80):
  a,b,e=measure(x[q[ix]],y0[p[ix]]);c,d,f=measure(x[q[ix]],y0[n[ix]])
  out.append((a-c).sign().to(t.int8));total.append(t.stack([a.double().sum(0),c.double().sum(0),b.sum(0),d.sum(0)]));errors.extend([e,f])
 rows.append(t.cat(out));summary.append(t.stack(total).sum(0));print(layer,flush=True)
err=t.stack(errors).max().item();print('identity',err);assert err<1.e-4
np.savez_compressed('p714.npz',win=t.stack(rows,1).cpu().numpy(),s=t.stack(summary).cpu().numpy(),e=err,ids=I);print('done')
