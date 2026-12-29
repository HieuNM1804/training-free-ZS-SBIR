import hashlib,json,numpy as np,torch as t,sys
from torch.nn import functional as F
from pathlib import Path
from experiments.one_sketch.visual import VisionTransformer
t.set_num_threads(1);t.manual_seed(42);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);I=np.arange(k,83,2);m=json.loads(Path('cache.json').read_text());ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert hashlib.sha256(ck.read_bytes()).hexdigest()==m['sha']
w=t.jit.load(str(ck),map_location='cpu').state_dict();V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({n[7:]:x for n,x in w.items() if n.startswith('visual.')});V=V.eval().requires_grad_(False).float().cuda();del w
def load(s):
 p=Path(s+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==m[s][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,2,50,768)).cuda()
L=t.arange(49,device='cuda');u=t.cat([L[L%7<6],L[:42]]);v=t.cat([L[L%7<6]+1,L[:42]+7]);perm=t.randperm(49,device='cuda');checks=[]
root=Path('/kaggle/working/abd630');folder=root/str(k);cache=json.loads((folder/'cache.json').read_text())
def other(n):
 p=folder/(n+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[n][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
G=other('p')[cache['N']:,0];O=other('ref').reshape(83,32,4,512)[k::2].flatten(0,1)[:,:3];T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512) and len(G)==1328
D=(90*(G@T.T)).softmax(1);del G
b,c=V.transformer.resblocks[10:];a=c.attn;wq,wk,wv=a.in_proj_weight.chunk(3);bq,_,bv=a.in_proj_bias.chunk(3)
init=V.ln_pre(V.class_embedding+V.positional_embedding[0]);q0=F.linear(c.ln_1(init),wq,bq).view(12,64);bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
x=load('ref')[:,1];z=c.ln_1(x);q=F.linear(z[:,0],wq,bq).view(-1,12,64);keys=F.linear(z[:,1:],wk).view(-1,49,12,64);vs=F.linear(z[:,1:],wv).view(-1,49,12,64)
pi=((keys*q[:,None]).sum(-1)/8).softmax(1);msg=(pi[...,None]*vs).sum(1);d=msg-vs.mean(1);h=x[:,0]+a.out_proj(msg.flatten(1)+bv);b=F.normalize(V.ln_post(h+c.mlp(c.ln_2(h)))@V.proj,dim=1);err=(b-O[:,1]).norm(dim=1).max().item();assert err<.00005
E=t.einsum('nhc,whc->nhw',d,a.out_proj.weight.view(768,12,64));E=(((E-E.mean(-1,keepdim=True))*V.ln_post.weight)@V.proj).double();C=t.cov(T.double().T)
def stats(g):
 e=g.diagonal(dim1=1,dim2=2).sum(1);return (g.sum((1,2))-e)/(11*e),e
l,j=stats((E@C)@E.mT);r,u=stats(E@E.mT);p=(90*(O[:,1]@T.T)).softmax(1);M=t.stack([l,r,(p*p.log()).sum(1),p.max(1).values,j,u],1);assert M.isfinite().all();assert ((l<=1)&(l>=-1/11)).all()
np.savez_compressed('p749.npz',ids=I,v=M.cpu().numpy(),err=err,hashes=[m['ref'][0],cache['ref'][0],cache['p'][0]]);print('done',err)
