"""P222. Parameter-only test. Run on the CPU with the approved CLIP checkpoint."""
import torch as t,torch.nn.functional as F,json,hashlib
from pathlib import Path
t.set_num_threads(1);t.set_grad_enabled(False);t.manual_seed(42)
p,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
sha=hashlib.sha256(p.read_bytes()).hexdigest()
assert sha=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
s=t.jit.load(str(p),map_location='cpu').state_dict()
def v(k):return s['visual.'+k].double()
def b(k):return v('transformer.resblocks.11.'+k)
w=b('attn.in_proj_weight');bias=b('attn.in_proj_bias');o=b('attn.out_proj.weight');bo=b('attn.out_proj.bias')
g=b('ln_1.weight');beta=b('ln_1.bias');d=len(g);V=w.chunk(3)[2];T=v('ln_post.weight')[:,None]*v('proj');L=T-T.mean(0)
M=V.T@o.T@L;A=M*g[:,None];a=beta@M;R=(A-A.mean(0)).norm()*(d/(d-1))**.5
q=F.layer_norm(v('class_embedding')+v('positional_embedding')[0],(d,),v('ln_pre.weight'),v('ln_pre.bias'))
x=t.cat((q[None,None].expand(16,1,d),t.randn(16,49,d,dtype=t.double)),1);z=F.layer_norm(x,(d,))
def get(l):
 h=z*g+(1-l)*beta;B=bias+w@(l*beta)
 Q,K,U=F.linear(h,w,B).reshape(16,50,3,12,64).unbind(2)
 P=(t.einsum('nhd,nkhd->nhk',Q[:,0],K[:,1:])/8).softmax(-1)
 y=t.einsum('nhk,nkhd->nhd',P,U[:,1:]).flatten(1)
 out=F.linear(y,o,bo);zero=F.linear(V@((1-l)*beta)+B.chunk(3)[2],o,bo)
 fp=F.linear(y-B.chunk(3)[2],o)@L
 return P,out,(out-zero)@L,fp
P,O,C,X=get(0);errors=[]
for j in [-1.,.5,1.,2.]:
 u,h,f,r=get(j);e=[float(k.abs().max())for k in (u-P,h-O,f-C,r-X+j*a)]
 assert max(e)<1e-9;errors.append(e)
assert (get(1.)[-1]-C).abs().max()<1e-9
print(json.dumps(dict(seed=42,checkpoint=sha,rms=float(R),shift=float(a.norm()),ratio=float(a.norm()/R),error=errors,maxerr=max(map(max,errors)),H1=bool(a.norm()>.01*R),H2=True,synthetic=True)))
