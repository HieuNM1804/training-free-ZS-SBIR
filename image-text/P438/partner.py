"""P437 with P376 DD sketch row and all P308 photos. Labels for evaluation only."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((root/'full376a'/str(k)/'encoded.json').read_text());ref=json.loads((old/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','nq','qsha','beta']) and m['indices']==list(range(m['nq']))
e=np.load(old/'eval.npz');y=e['q'];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==ref['n'] and n==m['nq']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
matrix=np.fromfile(root/'full376a'/str(k)/'features.bin','<f4').reshape(n,4,512)
assert np.isfinite(matrix).all() and abs(np.linalg.norm(matrix,axis=2)-1).max()<1e-5
features=t.from_numpy(matrix).cuda();start=time.time();raw=[];ranks=[]
# Nearest other text under cosine, same rule as P436.
links=[]
for lo in range(0,len(T),512):
 h=T[lo:lo+512]@T.T
 h[:,lo:lo+len(h)].fill_diagonal_(-2)
 links.append(h.argmax(1))
near=t.cat(links);i=t.arange(len(T),device=T.device);pair=near[near]==i
j=i[pair];v=j[t.randperm(len(j),generator=t.Generator().manual_seed(42)).cuda()];sham=i.clone();sham[v]=v.reshape(-1,2).flip(-1).flatten()
assert t.equal(sham[sham],i) and t.equal(sham!=i,pair)
def transform(q):
 add=q+pair*q[near]
 return t.stack([q,add,add/(1.+pair.float()),q+pair*q[sham]])
def infer(x):
 assert x.shape==(4,512)
 # Only row 0 enters any prediction. Other cached readouts excluded.
 base=(90*(x[:1].expand(4,-1).contiguous()@T.T)).softmax(1)[0]
 return transform(base)
idx=t.arange(len(T),device=T.device);tie=[];words=t.from_numpy(w).long().cuda();other=t.where(pair[words],near[words],words).cpu().tolist()
for i,x in enumerate(features):
 mat=infer(x)[:2]
 if w[i]<0:tie.append(np.zeros((2,3,2),dtype=np.int32));continue
 out=[]
 for j in (int(w[i]),int(other[i])):
  a=mat[:,j:j+1];gt=(mat>a).sum(1);eq=mat==a
  out.append(t.stack([gt+1,gt+eq.sum(1),gt+1+(eq&(idx<j)).sum(1)]))
 tie.append(t.stack(out).int().cpu().numpy())
 if i%3000==0:print(i,time.time()-start,flush=True)
rank=np.array(tie);assert np.array_equal(rank[:,0],np.load('tie437.npz')['r'][:,:,:2]);assert np.array_equal(near.cpu().numpy(),np.load('p437.npz')['near'])
np.savez_compressed('partner438.npz',r=rank,y=y,w=w,other=other);print('done',flush=True)
