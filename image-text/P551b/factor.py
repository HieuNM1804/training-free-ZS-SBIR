"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
new=root/'assign525a'/str(k);meta=json.loads((new/'encoded.json').read_text());assert all(meta[a]==m[a] for a in ['qsha','model','nq','beta','indices'])
part=t.from_numpy(np.fromfile(new/'features.bin','<f4').reshape(n,-1)).cuda()
checks=(part[:,:512]-X[:,0]).abs().max().item();assert checks<1e-5
from hashlib import sha256
import torch.nn.functional as F
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert sha256(ck.read_bytes()).hexdigest()==m['model']
sys.path.insert(0,str(base.parent));from experiments.one_sketch.visual import VisionTransformer
v=VisionTransformer(224,32,768,12,12,512)
v.load_state_dict({j[7:]:l for j,l in t.jit.load(str(ck),map_location='cpu').state_dict().items() if j.startswith('visual.')});v=v.float().cuda().eval();b=v.transformer.resblocks[11];W=b.attn.out_proj;bv=b.attn.in_proj_bias.chunk(3)[2]
K=v.ln_post.weight[:,None]*v.proj;J=W.weight.T.reshape(12,64,768)@(K-K.mean(0))
def route(CLS,a,V,x,T):
 L=90*(x@T.T)[0];mu=T[L.topk(32).indices].mean(0);az=a.sort(1).values;D=V@J
 ids=L.topk(32).indices;U=T[ids];H=(D@(U-mu).T).permute(2,0,1)
 opt=t.empty_like(H).scatter_(-1,H.argsort(-1),az.expand_as(H));assert t.equal(opt.sort(-1).values,az.expand_as(opt))
 h=CLS+W((opt.unsqueeze(-2)@V).flatten(1)+bv);Z=F.normalize(v.ln_post(h+b.mlp(b.ln_2(h)))@v.proj,dim=1)
 Y=90*(Z@T.T)
 return L,Y,ids
choice=[]
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
gaps=[];ratio=[]
for i,x in enumerate(X):
 c=part[i,512:1280];a=part[i,1280:1868].reshape(12,49);V=part[i,1868:39500].reshape(12,49,64)
 L,Y,ids=route(c,a,V,x,T);j=L.argsort(descending=True);w0=j[32:512];assert t.equal(j[:32].sort().values,ids.sort().values)
 cut=Y.topk(32,1).values[:,-1];score=Y[:,w0]-cut[:,None];ch=score>=0
 # integral: number of routes retrieving each word, margin relative to the threshold.
 mean=score.mean(0);sd=score.std(0);metrics=t.stack([ch.float().sum(0),mean,sd,score.max(0).values,L[w0]-L[j[31]]]);choice.append(metrics.cpu().numpy());hit.append(w0.cpu().numpy())
 if i%250==0:print(i,flush=True)
np.savez_compressed('p551b.npz',v=np.array(choice,dtype='<f2'),tokens=np.array(hit,dtype='<u2'),idx=m['indices'],y=y,w=w,qsha=m['qsha']);print('done',flush=True)