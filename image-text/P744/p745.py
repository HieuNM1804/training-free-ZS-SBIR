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
G=other('p')[cache['N']:].reshape(83,16,4,512)[I];Q=O[:,1].reshape(len(I),16,2,512);Z=(90*(Q@T.T)).softmax(-1)@T-T.mean(0)
x=load('photo')[:,1];z=c.ln_1(x)[:,1:];vals=F.linear(z,wv).reshape(len(x),49,12,64);W=a.out_proj.weight
alpha=F.linear(z,bank).softmax(1);score=alpha.mean(2)
def proj(v):
 h=F.linear(v,W);return ((h-h.mean(-1,keepdim=True))*V.ln_post.weight)@V.proj
msg=(alpha.unsqueeze(-1)*vals).sum(1).flatten(1);fp=F.normalize(proj(msg),dim=-1);err=float((fp-G[:,:,3].reshape(-1,512)).norm(dim=-1).max());print('err',err,flush=True);assert err<.00005
patch=proj(vals.flatten(2));patch=patch-patch.mean(1,keepdim=True);patch=F.normalize(patch-(patch*fp[:,None]).sum(-1,keepdim=True)*fp[:,None],dim=-1)
# Axes are class, photo, sketch source, sketch slot, patch.
idx=score.argsort(dim=-1);shuf=idx[:,perm];j=t.arange(16,device='cuda');stats=[]
for X in [Q,Z]:
 X=F.normalize(X-X.mean(1,keepdim=True),dim=-1);r=t.einsum('cpsd,cfkd->cfpsk',X,patch.reshape(len(I),16,49,512)).double();rows=[]
 for S in [idx[:,:24],idx[:,-24:],shuf[:,:24],idx]:
  h=r.gather(-1,S.reshape(len(I),16,1,1,-1).expand(-1,-1,16,2,-1));a,h2=h.unbind(3)
  C=a@h2.transpose(2,3)/S.shape[1];pair=C.diagonal(dim1=2,dim2=3);same=pair[:,j,j];elsewhere=(pair.sum(1)-same)/15
  swap=((C.sum(2)+C.sum(3))[:,j,j]-2*same)/30
  positive=a.clamp_min(0)*h2.clamp_min(0);positive=positive.mean(-1);pos=positive[:,j,j];other=(positive.sum(1)-pos)/15
  rows.append(t.stack([same,elsewhere,swap,pos,other],-1))
 stats.append(t.stack(rows,1).cpu().numpy())
np.savez_compressed('p745.npz',ids=I,err=err,v=np.stack(stats,1),mass=score.gather(1,idx[:,:24]).sum(-1).cpu().numpy(),hashes=[m['photo'][0],cache['ref'][0],cache['p'][0]]);print('done')
