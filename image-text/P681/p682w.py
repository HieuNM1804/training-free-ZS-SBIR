import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);meta=json.loads(Path('cache.json').read_text());I=np.arange(83)[k::2];half=t.randperm(49)[:24]
def load(name,dims):
 p=Path(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name][0]
 a=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(len(I),16,*dims,50,512)).cuda();assert (a[...,:49,:].sum(-2)-a[...,49,:]).norm(dim=-1).max()<2e-5
 return a
G=t.empty(83,16,50,512,device='cuda')
for h in [0,1]:
 d=Path.cwd().parent/str(h);p=d/'photo.bin';assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((d/'cache.json').read_text())['photo'][0]
 G[h::2]=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,16,50,512).copy()).cuda()
G=G.flatten(0,1);X=load('ref',[2]);norm=t.nn.functional.normalize

def parts(z):
 g=norm(z[:,49],dim=1)
 c=z[:,:49]
 r=c-(c*g[:,None]).sum(2,keepdim=True)*g[:,None]
 return g,norm(r.flatten(1),dim=1).reshape_as(r)

root=Path('/kaggle/working/abd630');d=root/str(k);m=json.loads((d/'cache.json').read_text());assert m['sha']==meta['sha']
def get(name):
 p=d/(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==m[name][0]
 return t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,4,512)).cuda()
P=get('p')[m['N']:];Q=get('ref').view(83,32,4,512)[k::2].flatten(0,1)
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
g,R=parts(G);errP=t.norm(P[:,3]-g,dim=1).max();assert errP<3e-5,errP
post=lambda x:(90*(x@T.T)).softmax(-1)

S=parts(X.reshape(-1,50,512))[1]
def odds(p,h):
 M=(h*p[:,None])@h.transpose(1,2);c=((M@h)*h).sum(1);u=p/c
 assert c.min()>0 and u.max()<1.001 and u.isfinite().all()
 return u
def read(x,r,ctrl=False):
 p=post(x);h=norm(r@T.T,dim=1);v=odds(p,h)
 return (p,v,odds(p,h.roll(1,-1))) if ctrl else (p,v)

B=t.cat([post(x) for x in P[:,0].split(8)]);L=t.arange(1328,device='cuda');val=[]
# Exact path decomposition via adjacent swaps, using linear interpolation in log scores.
def swaps(X,target,orig):
 o=X.topk(len(L)).indices;rank=o.argsort(1);hit=L//16==target;pos=L[hit];neg=L[~hit];z=hit[o].double();ap=(z*z.cumsum(1)/(L+1)).sum(1)/16
 flip=rank[:,pos,None]<rank[:,None,neg];i,j=(flip[0]!=flip[1]).nonzero(as_tuple=True)
 a,b=pos[i],neg[j];X=X.double().log();raw=(orig[a].double().log()-orig[b].double().log()).abs();
 # Distinguish ties using the already observed order. Preserve every strict ranking.
 gap=-X.gather(1,o).diff(dim=1);gap=t.where(gap>0,gap,1.).amin(1,keepdim=True)
 rnd=((rank*7919+t.arange(2,device='cuda')[:,None]*281)%1129).double()/1129
 X=X-(rank.double()+0.3*rnd)*(gap/(2*len(L)));assert t.equal(X.argsort(1,descending=True),o)
 d=X[:,a]-X[:,b];f=d[0]/(d[0]-d[1]);assert f.isfinite().all() and (f>=0).all() and (f<=1).all()
 s=X[0]+f[:,None]*(X[1]-X[0]);m=t.arange(len(i),device='cuda');ahead=s>s[m,a,None];ahead[m,a]=False;ahead[m,b]=False
 l=ahead[:,pos].sum(1)+1;r=ahead.sum(1)+1;credit=l.double()/(16*r*(r+1));gain=d[0]<0;near=raw<np.log(1.05)
 vals=[]
 for group in (near,~near):
  for sign in (gain,~gain):
   keep=group&sign;vals.extend([keep.sum(),credit[keep].sum()])
 err=(ap[1]-ap[0]-(credit[gain].sum()-credit[~gain].sum())).abs();return t.stack([*ap,*vals,err])
for i,q in enumerate(Q):
 a,b=read(q[None,0],S[i:i+1]);a=a[0];b=b[0];scores=t.stack([B@a,B@b]);normed=t.stack([scores[0],B@(b/b.sum())]);target=int(I[i//32]);rows=[swaps(scores,target,scores[0]),swaps(((normed+1)*.5).cpu().cuda(),target,scores[0])];val.append(t.stack(rows))
 if i%300==0:print(i)
V=t.stack(val);print('error',V[:,:,-1].amax(0));np.savez_compressed('p682w.npz',v=V.cpu().numpy(),ids=I);print('done')
