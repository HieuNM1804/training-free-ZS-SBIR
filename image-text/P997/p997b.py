import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
import time
start=time.time()
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
idx=meta['idx']
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha'])
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda()
ref=np.load('p931b.npz');m=np.load('p952b.npz');assert all(np.array_equal(r['idx'],idx)for r in (ref,m))
with open('map952.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(m['sha'])
Z=np.memmap('map952.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1);M=t.from_numpy(Z[:,3170:].copy()).reshape(-1,49,512).cuda();perm=t.randperm(512).cuda();sh=t.randperm(49).cuda();unit=lambda x:t.nn.functional.normalize(x,dim=-1)
rot=t.randperm(16).cuda()
def probe(q,p,qm,pm):
 a=post(q);b=post(p);Z=T[(a*b).topk(32).indices].double();q0=q.double();p0=p.double()
 def cross(z):
  z=unit(z);h=z[:,::2]@z[:,1::2].transpose(1,2);h=h-h.mean(1,True);return (h-h.mean(2,True)).flatten(1)
 dot=lambda a,b:(a*b).sum(1);L=unit(cross(Z));res=lambda h:unit(h-dot(h,L)[:,None]*L)
 def maps(v,m):
  v=unit(v)[:,None];u=Z-(Z*v).sum(-1,True)*v;m=m.double();z=u@m.transpose(1,2);return cross(z-z.mean(2,True)),res(cross(u))
 x,tx=maps(q0,qm);y,ty=maps(p0,pm);shuf=res(y).view(-1,16,16)[:,:,rot].flatten(1)
 return t.stack([dot(res(x),res(y)),dot(res(x),shuf),dot(unit(x),unit(y)),dot(tx,ty),dot(q,p),dot(a,b)],1).cpu().numpy()
H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])
def one(x):return (post(t.from_numpy(x).view(6,512).cuda())@H.T)[[3,5]].cpu()
S=t.stack([one(x)for x in Q]);print('frozen');labs=t.from_numpy(np.load('labels.npz')['p']);cut=N
def bracket(s,c):
 g=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.);ix=g.topk(N).indices;hit=labs[ix]==c;p=ix[:cut][hit[:cut]];b=ix[~hit];j=t.searchsorted(-g[b],-g[p])-1;l=t.searchsorted(-g[b],-g[p],right=True);h=(j>=0)&(l<len(b));u=b[j.clamp_min(0)];v=b[l.clamp_max(len(b)-1)];a=s[p].log();r=s[u].log();z=s[v].log();h=h&(r-a<=.05)&(a-z<=.05)&(r>a)&(a>z)
 if not h.any():return np.full(3,-1),-1
 i=t.where(h)[0][0];ids=t.stack([p[i],u[i],v[i]]);return ids.numpy(),int(t.where(ix==ids[0])[0][0])+1
out=[];err=[];ranks=[];chosen=[]
for j,x in enumerate(Q):
 row=[];rd=[];sel=[];vec=t.from_numpy(x).view(6,512).cuda()
 for h in (0,1):
  ids,depth=bracket(S[j,h],int(ref['y'][j]));ids=np.asarray(ids).astype(int);assert ids.shape==(3,)
  if depth<0:
   assert (ref['R'][j,h,:3]<0).all();row.append(np.zeros((3,6)));rd.append(-1);sel.append(ids);continue
  assert ids.min()>=0
  old=ref['R'][j,h,:3].astype(int);assert np.array_equal(old,ids) if (not k or depth<=200) else (old<0).all()
  v=probe(vec[[3+2*h]].expand(3,-1),F[ids],M[N+j:N+j+1].expand(3,-1,-1),M[ids]);err.append(abs(v[:,-1]-S[j,h,ids].numpy()).max());row.append(v);rd.append(depth);sel.append(ids)
 out.append(row);ranks.append(rd);chosen.append(sel)
assert max(err)<1e-4 and np.isfinite(out).all()
np.savez_compressed('p997b.npz',code=sha(__file__),ref=sha('p996.npz'),idx=idx,y=ref['y'],ranks=ranks,chosen=chosen,O=out,err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
