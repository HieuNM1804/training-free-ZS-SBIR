"""Kaggle CPU invariants only. No labels passed to an encoder, no rankings."""
from experiments.one_sketch.evaluate import ext1_paths,pixels,data
from experiments.one_sketch.worker import VisionTransformer,CHECKPOINT_SHA,CLIP_MEAN,CLIP_STD
from pathlib import Path
import torch as t, torch.nn.functional as F,json,hashlib
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from paths import encode
from paths import project

t.set_num_threads(1);t.manual_seed(42);t.set_grad_enabled(False)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert hashlib.sha256(ck.read_bytes()).hexdigest()==CHECKPOINT_SHA
v=VisionTransformer(224,32,768,12,12,512)
v.load_state_dict({k[7:]:x for k,x in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')},strict=True)
v=v.float().eval().requires_grad_(False)
perm=t.randperm(49,generator=t.Generator().manual_seed(42))
phot,sk=ext1_paths(sorted(data.UNSEEN_CLASSES['sketchy_1']),True)
def check(rgb):
 x=(t.as_tensor(rgb.copy()).permute(2,0,1).contiguous().float()[None]/255-t.tensor(CLIP_MEAN)[:,None,None])/t.tensor(CLIP_STD)[:,None,None]
 r=encode(v,x,perm)[0];e={}
 def eq(n,a,b):
    e[n]=float((a-b).abs().max());assert e[n]<1e-5,(n,e[n])
 eq('native',r[0],F.normalize(v(x),dim=-1)[0])
 z=v.conv1(x).flatten(2).transpose(1,2)
 z=v.ln_pre(t.cat([v.class_embedding.expand(1,1,-1),z],1)+v.positional_embedding).transpose(0,1)
 for b in v.transformer.resblocks[:10]:z=b(z)
 b=v.transformer.resblocks[10];y=z+b.attention(b.ln_1(z));u=y+b.mlp(b.ln_2(y))
 b=v.transformer.resblocks[-1];att=b.attn;Wq,Wk,Wv=att.in_proj_weight.chunk(3);q=F.linear(b.ln_1(v.ln_pre(v.class_embedding+v.positional_embedding[0])),Wq,att.in_proj_bias[:768]).view(12,64)
 head=lambda h:h[:,0].reshape(49,12,64).transpose(0,1)
 def logits(h):return (head(F.linear(b.ln_1(h)[1:],Wk))*q[:,None]).sum(-1)/8
 L,M,N=map(logits,(z,y,u))
 def H(x):return (x-x.mean(-1,True))*v.ln_post.weight@v.proj
 def raw(l,x):return H(F.linear((l.softmax(1)[:,None]@head(F.linear(b.ln_1(x)[1:],Wv))).flatten(),att.out_proj.weight))
 g=H(F.linear(F.linear(b.ln_1(u)[1:,0],Wv),att.out_proj.weight)).double()
 A=g-g[:1];P=t.linalg.pinv(A)@A
 f=raw(N,u).double();h=g[0]+(f-g[0])@P
 eq('FP',r[1],F.normalize(f,dim=0));eq('both',r[6],F.normalize(h,dim=0))
 eq('mean',r[5],F.normalize(N.softmax(1).mean(0).double()@g,dim=0))
 eq('shared',r[7],F.normalize(N.mean(0).softmax(0).double()@g,dim=0))
 eq('orthogonality',((f-h)@A.T)/A.norm().clamp_min(1e-9),t.zeros(49))
 eq('angle',r[1]@r[9],r[1]@r[6]);eq('same',r[1],encode(v,x,perm.flip(0))[0,1])
 return e
out={}
for name,files in [('photo',phot),('sketch',sk)]:
 a=[check(pixels(files[i])) for i in (0,len(files)//3,len(files)//2,len(files)-1)]
 out[name]={k:max(x[k] for x in a) for k in a[0]}
print(json.dumps(dict(checkpoint=CHECKPOINT_SHA,N=8,atol=1.e-5,maxima=out)))
