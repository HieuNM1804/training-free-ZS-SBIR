"""Kaggle CPU invariants only. No labels passed to an encoder, no rankings."""
from experiments.one_sketch.evaluate import ext1_paths,pixels,data
from experiments.one_sketch.worker import VisionTransformer,CHECKPOINT_SHA,CLIP_MEAN,CLIP_STD
from pathlib import Path
import torch as t, torch.nn.functional as F,json,hashlib
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from paths import encode
from rigid_check import translations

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
 eq('native',r[0],F.normalize(v(x),dim=-1)[0]);eq('roundtrip',r[0],r[15]);eq('49',r[5],r[6])
 z=v.conv1(x).flatten(2).transpose(1,2)
 z=v.ln_pre(t.cat([v.class_embedding.expand(1,1,-1),z],1)+v.positional_embedding).transpose(0,1)
 for b in v.transformer.resblocks[:10]:z=b(z)
 b=v.transformer.resblocks[10];y=z+b.attention(b.ln_1(z));d,s,_=translations(z,y,b.ln_2.eps)
 def ln(u):return F.layer_norm(u[1:,0],(768,),eps=b.ln_2.eps)/768**.5
 for j,o in enumerate((d,s)):
    eq('gram'+str(j),ln(o)@ln(o).T,ln(y)@ln(y).T)
    h=ln(o)-ln(y);eq('dist'+str(j),h,h.mean(0));eq('cls'+str(j),o[0],y[0])
 eq('angle',(ln(d)-ln(y)).norm(dim=-1),(ln(s)-ln(y)).norm(dim=-1))
 z=y+b.mlp(b.ln_2(y));b=v.transformer.resblocks[11];u=b.ln_1(z);mask=t.zeros(50,50);mask[0,0]=-t.inf
 a=z+b.attn(u,u,u,attn_mask=mask,need_weights=False)[0];a=a+b.mlp(b.ln_2(a))
 unit=lambda x:F.normalize(x,dim=-1)
 eq('mask',unit(v.ln_post(a[0])@v.proj)[0],r[6])
 q,k,val=F.linear(u,b.attn.in_proj_weight,b.attn.in_proj_bias).chunk(3,-1)
 head=lambda y:y.contiguous().view(50,12,64).transpose(0,1)
 for name,j,key in [('QQ',11,q),('QK',12,k)]:
    h=t.bmm((t.bmm(head(q),head(key).transpose(1,2))/8).softmax(-1),head(val))
    m=b.attn.out_proj(h.transpose(0,1).contiguous().view(50,768))
    eq(name,unit(unit(v.ln_post(m)[1:]@v.proj).mean(0)),r[j])
 return e
out={}
for name,files in [('photo',phot),('sketch',sk)]:
 a=[check(pixels(files[i])) for i in (0,len(files)//3,len(files)//2,len(files)-1)]
 out[name]={k:max(x[k] for x in a) for k in a[0]}
print(json.dumps(dict(checkpoint=CHECKPOINT_SHA,N=8,atol=1.e-5,maxima=out)))
