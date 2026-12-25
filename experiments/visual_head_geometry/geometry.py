from pathlib import Path
import hashlib, json
import torch as t
from experiments.one_sketch.paths import prepare,center
t.set_grad_enabled(False);t.set_num_threads(1)
f=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
ck=hashlib.sha256(f.read_bytes()).hexdigest();assert ck=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
s=t.jit.load(str(f),map_location='cpu').state_dict();get=lambda k:s['visual.'+k].float().double()
W=get('transformer.resblocks.11.attn.out_proj.weight');P=get('proj');g=get('ln_post.weight');B=(center(W.T)*g)@P
A,Fake,white,D,N,G,H=prepare(B)
results={}
for name,vis,within,null in [('head',A,D,N),('sham',Fake,G,H)]:
 U=t.linalg.solve(within,B);F=U.T@U;e,Q=t.linalg.eigh(F)
 err=dict(gram=within@within.T-vis@vis.T-null@null.T,removed=null@U,project=vis-B@(Q*e.rsqrt())@Q.T,white=white.T@white-t.eye(512))
 out={k:v.abs().max().item() for k,v in err.items()};assert max(out.values())<1e-8
 out.update(bounds=[float(e[0]),float(e[-1])],effective_rank=float(e.sum()**2/e.square().sum()),rank=int(t.linalg.matrix_rank(U)),lost=int(t.linalg.matrix_rank(null,atol=1.e-8)))
 results[name]=out
print(json.dumps(dict(ck=ck,operators=results)))
