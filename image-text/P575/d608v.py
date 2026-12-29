from pathlib import Path
import torch as t,sys,numpy as np,json
k=int(sys.argv[1]);t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
p=Path.cwd().parent;w=53*512+49
refs=np.memmap('ref.bin',dtype='<f4',mode='c',shape=(83,16,2,w))
g=np.empty((83,16,2048),np.float32)
for h in [0,1]:
 d=p/str(h);n=len(range(h,83,2));assert json.loads((d/'photos585.json').read_text())['N']==16*n
 g[h::2]=np.memmap(d/'refs585.bin',dtype='<f4',mode='c',shape=(n,16,w))[:,:,:2048]
T=t.load(p/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
G=t.from_numpy(g.reshape(-1,4,512)).cuda()
D=(90*(G[:,0]@T.T)).softmax(-1)
def score(z):return t.stack([G[:,3]@z[3],D@(90*(z[0]@T.T)).softmax(0)])
vals=[];ctrl=[];t.set_num_threads(2)
for i in range(k,83,2):
 A=[]
 for j in range(16):
  sc=t.stack([score(t.from_numpy(r[:2048].copy()).cuda().reshape(4,512))for r in (refs[i,j,0],refs[i,j,1],g[i,j])]);A.append(((sc+1)*.5).cpu())
 x=t.stack(A);assert x.isfinite().all()
 neg=t.cat([x[...,:16*i],x[...,16*(i+1):]],-1)
 q=x[...,16*i:16*i+16,None]-neg.unsqueeze(-2)
 wrong=(q<0);tie=q==0
 y=(q[:,[1,0]]>0).int()+tie[:,[1,0]].int()*2
 p=(q[:,2:3]>0).int()+tie[:,2:3].int()*2
 m=(~t.eye(16,dtype=t.bool))[:,None,None,:,None]
 order=x[:,:2].topk(1328).indices;rank=order.argsort(-1)+1
 pos=rank[...,16*i:16*i+16,None];negR=t.cat([rank[...,:16*i],rank[...,16*(i+1):]],-1)
 before=negR.unsqueeze(-2)<pos
 loss=before.double()/(16.*pos.double())
 active=wrong[:,:2]&m;C=3*y+p
 same=t.stack([y==1,(p==1).expand_as(y),(y==1)&(p==1)],-1).double()
 # same has shape source, slot, method, positive, negative, test
 positive=same[t.arange(16),:,:,t.arange(16)].permute(1,2,0,3,4).unsqueeze(0)
 # For equal indices the two exclusions coincide. There are 15 controls there, with zero AP weight.
 excluded=~m
 count=14+excluded.int()
 other=(same.sum(0,keepdim=True)-same-positive*m[...,None])/count[...,None]
 w=(loss*active).unsqueeze(-1)
 assert (other>=0).all() and (other<=1).all() and (w*excluded[...,None]).sum()==0
 if i in [k,82-k]:
  for j in range(16):
   for l in range(16):
    sources=[s for s in range(16) if s!=j and s!=l]
    exact=same[sources,:,:,l].mean(0)
    assert (exact-other[j,:,:,l]).abs().max()<1.e-12
 vals.append(t.cat([w,w*same,w*other],-1).sum((3,4)).numpy())
np.savez_compressed('d608v.npz',v=vals,ids=np.arange(k,83,2));print('done')
