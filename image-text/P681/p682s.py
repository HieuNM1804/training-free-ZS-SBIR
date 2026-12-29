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
 # Use order of each positive in the two ranked lists. Path first moves all positives toward top, then toward bottom, and vice versa. In each direction preserve relative order within both groups. Each crossing charged by AP difference at that rank. Different positive identities can occupy slot l. This check is complementary to the log interpolation path.
 def path(toward):
  neg_order=o[toward,~hit[o[toward]]];pos_order=o[toward,hit[o[toward]]]
  n0=rank[0].gather(0,o[0,hit[o[0]]])-t.arange(16,device='cuda');n1=rank[1].gather(0,o[1,hit[o[1]]])-t.arange(16,device='cuda')
  l=t.arange(1,17,device='cuda')[:,None];z=t.arange(1,len(neg)+1,device='cuda')[None,:]
  gain=(z>n1[:,None])&(z<=n0[:,None]);loss=(z>n0[:,None])&(z<=n1[:,None]);r=l+z
  cost=l.double()/(16*r*(r-1));near=(orig[pos_order,None].double().log()-orig[neg_order][None,:].double().log()).abs()<np.log(1.05)
  vals=[]
  for group in (near,~near):
   for sign in (gain,loss):
    keep=group&sign;vals.extend([keep.sum(),cost[keep].sum()])
  err=(ap[1]-ap[0]-cost[gain].sum()+cost[loss].sum()).abs();return t.stack([*ap,*vals,err])
 return path(0)
for i,q in enumerate(Q):
 a,b=read(q[None,0],S[i:i+1]);a=a[0];b=b[0];scores=t.stack([B@a,B@b]);normed=t.stack([scores[0],B@(b/b.sum())]);target=int(I[i//32]);rows=[swaps(scores,target,scores[0]),swaps(((normed+1)*.5).cpu().cuda(),target,scores[0])];val.append(t.stack(rows))
 if i%300==0:print(i)
V=t.stack(val);print('error',V[:,:,-1].amax(0));np.savez_compressed('p682s.npz',v=V.cpu().numpy(),ids=I);print('done')
