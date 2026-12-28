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
words=t.tensor(e['w'],device='cuda').long();words=words[words>=0];nd=len(words);rows=[];err=[];start=time.time()
for i,x in enumerate(X):
 c=part[i,512:1280];a=part[i,1280:1868].reshape(12,49);V=part[i,1868:39500].reshape(12,49,64)
 L=90*(x@T.T);L=L[0];ids=L.argsort(descending=True);winner=ids[0]
 B=T[ids[:32]].double();Q,R=t.linalg.qr((B[:-1]-B[-1]).T,mode='reduced');assert R.diag().abs().min()>1e-6
 D0=T[words].double()-B.mean(0);S=(D0@Q)@Q.T;U=D0-S
 H=(V@(J@S.float().T)).permute(2,0,1);az=a.sort(1).values;perm=H.argsort(-1);opt=t.empty_like(H).scatter_(-1,perm,az.expand_as(H))
 alpha=t.cat([a[None],opt]);pre=c+W((alpha.unsqueeze(-2)@V).flatten(1)+bv);mlp=b.mlp(b.ln_2(pre));Y=pre+mlp
 def lin(y):return (y-y.mean(-1,keepdim=True))@K
 sig=((Y[0]-Y[0].mean()).square().mean()+v.ln_post.eps).sqrt();bias=sig*(v.ln_post.bias@v.proj)
 frozen=lin(pre+mlp[0])+bias;Z=F.normalize(v.ln_post(Y)@v.proj,dim=1)
 err.append((Z[0]-x[0]).abs().max().item());Z[0]=x[0];log=90*(Z@T.T);log[0]=L
 D=t.arange(nd,device='cuda');val=log[1+D,words];Fz=90*(F.normalize(frozen[1:],dim=1)@T.T)
 r0=(L[None]>L[words,None]).sum(1)+1;r1=(log[1:]>val[:,None]).sum(1)+1;r2=(Fz>Fz[D,words,None]).sum(1)+1
 inc=90*(Z[1:]-Z[0]).double();hold=(inc*U).sum(1);baseU=90*(Z[0].double()*U).sum(1)
 rows.append(t.stack([r0,r1,r2,L[words]-L[winner],val-log[1:,winner],val-log[1:].amax(1),L[words],val,t.full_like(r0,winner),val-log[1:].mean(1),val-log[1:].topk(32,1).values[:,-1],log[1:].topk(32,1).values[:,-1]-log[1:].mean(1),hold,baseU,U.norm(dim=1),S.norm(dim=1),(S*U).sum(1)]).cpu().numpy())
assert max(err)<.00001
np.savez_compressed('p533.npz',v=rows,y=y,w=w,words=words.cpu().numpy(),idx=m['indices'],qsha=m['qsha'],err=max(err));print('done',time.time()-start,flush=True)
