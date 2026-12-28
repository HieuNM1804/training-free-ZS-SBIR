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
 ids=L.topk(32).indices;proposals.append(ids.cpu().numpy());U=T[ids];H=(D@(U-mu).T).permute(2,0,1)
 opt=t.empty_like(H).scatter_(-1,H.argsort(-1),az.expand_as(H));assert t.equal(opt.sort(-1).values,az.expand_as(opt))
 h=CLS+W((opt.unsqueeze(-2)@V).flatten(1)+bv);Z=F.normalize(v.ln_post(h+b.mlp(b.ln_2(h)))@v.proj,dim=1)
 Y=90*(Z@T.T);P0=L.expand_as(Y);lp=P0.log_softmax(1);loss=(lp.exp()*(lp-Y.log_softmax(1))).sum(1)
 def risk(r):
  jj=r[:,None];p=P0.scatter(1,jj,-t.inf).log_softmax(1).scatter(1,jj,0);q=Y.scatter(1,jj,-t.inf).log_softmax(1).scatter(1,jj,0)
  return (p.exp()*(p-q)).sum(1)
 risk0=risk(ids);assert t.isfinite(risk0).all();ii=t.stack([risk0.argmin(),loss.argmin(),risk(ids.roll(1)).argmin(),ids.new_zeros(())]);choice.append(ii.cpu().numpy())
 return t.cat([L[None],Y]).softmax(1)
choice=[];proposals=[];half=[]
import hashlib
ph=np.memmap(old/'posterior_p.bin','<f4','r',shape=(N,len(T)))
side=np.array([int(hashlib.sha256(b'42'+r.tobytes()).hexdigest()[-1],16)%2 for r in ph]);assert len(np.unique(side))==2
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
gaps=[];ratio=[]
for i,x in enumerate(X):
 c=part[i,512:1280];a=part[i,1280:1868].reshape(12,49);V=part[i,1868:39500].reshape(12,49,64)
 mat=route(c,a,V,x,T);ratio.append(mat.max(1).values.cpu().numpy());ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 ix=t.arange(32,device='cuda');jj=proposals[-1];jj=t.as_tensor(jj,device='cuda');q=mat[0];u=mat[1:];x=q[jj];z=u[ix,jj]
 def swap(src,old,new):
  tail=src.clone();tail[ix,jj]=0;tail=tail/tail.double().sum(1,keepdim=True).float();tail*=1-new[:,None];tail[ix,jj]=new;return tail
 mass=swap(q.expand_as(u),x,z);context=swap(u,z,x);mat=t.cat([mat,mass,context]);assert (mat.sum(1)-1).abs().max()<1e-5
 group=[]
 for st in range(0,len(mat),23):
  inp=mat[st:st+23];sc=(F.pad(inp,(0,0,0,23-len(inp)))@P.T)[:len(inp)].cpu();group.append(sc)
 scores=t.cat(group)
 views=[]
 for cols in (side==0,side==1,side>=0):
  kd=((scores[:,cols]+1.)*.5).clamp(t.finfo(t.float32).eps,1.);R=200 if k else kd.shape[1];order=kd.topk(R,sorted=True).indices
  rel=(g[cols][order]==int(y[i])).float();ap=rel.cumsum(1)/t.arange(1,R+1).float()*rel
  views.append(t.stack([ap.sum(1)/rel.sum(1).clamp_min(1),rel[:,:200].mean(1),rel.sum(1)]).numpy())
 half.append(views)
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p542.npz',v=half,proposals=proposals,side=side,choice=choice,y=y,w=w,idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',flush=True)