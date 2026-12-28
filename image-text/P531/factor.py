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
obs=[];ranks=[];controls=[];rates=[];errs=[];detail=[]
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
gaps=[];ratio=[]
for i,x in enumerate(X):
 c=part[i,512:1280];a=part[i,1280:1868].reshape(12,49);V=part[i,1868:39500].reshape(12,49,64)
 L=90*(x@T.T);L=L[0];ids=L.argsort(descending=True);winner=ids[0];u=max(0,int(w[i]));pos=int((ids==u).nonzero()[0,0]);r=ids[pos+1 if pos<len(T)-1 else pos-1]
 mu=T[ids[:32]].mean(0);G=T.mean(0);R=T[ids[-32:]].mean(0)
 C=T[u]-t.stack([T[winner],G,mu.norm()*T[winner],F.normalize(mu,dim=0),mu])
 H=(V@(J@C.T)).permute(2,0,1);az=a.sort(1).values;sortedH,perm=H.sort(-1)
 opt=t.empty_like(H).scatter_(-1,perm,az.expand_as(H));simplex=F.one_hot(H[0].argmax(1),49).float()
 alpha=t.stack([a,opt[0],opt[1],opt[2],opt[3],opt[4],simplex]);assert t.equal(alpha[1:6].sort(-1).values,az.expand(5,-1,-1))
 pre=c+W((alpha.unsqueeze(-2)@V).flatten(1)+bv);mlp=b.mlp(b.ln_2(pre));Y=pre+mlp
 def lin(y):return (y-y.mean(-1,keepdim=True))@K
 sig=((Y[0]-Y[0].mean()).square().mean()+v.ln_post.eps).sqrt();bias=sig*(v.ln_post.bias@v.proj)
 frozen=lin(pre+mlp[0])+bias;Z=F.normalize(v.ln_post(Y)@v.proj,dim=1)
 c0=C[0];M=frozen@c0;bound=M[0]+(sortedH[0]*az-H[0]*a).sum();upper=M[0]+H[0].amax(1).sum()-(H[0]*a).sum()
 errors=t.stack([(bound-M[1]).abs(),(upper-M[6]).abs(),(x[0]-Z[0]).abs().max()]);errs.append(errors.cpu().numpy());assert errors[-1]<.0001
 obs.append(t.stack([M[0],bound,upper]).cpu().numpy());log=90*(t.cat([Z,x[7:]])@T.T)[:7];log[0]=L
 detail.append(t.stack([log[:,u],log[:,winner],log.mean(1),log.topk(32,1).values[:,-1]]).cpu().numpy())
 ranks.append(((log>log[:,u,None]).sum(1)+1).cpu().numpy());controls.append(((log>log[:,r,None]).sum(1)+1).cpu().numpy());rates.append((log[:,u]-log[:,winner]).cpu().numpy())
 mat=log.softmax(1);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat[:2]])@P.T).cpu()[:7]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 truth=int(y[i]);labs=g[order[0]];pos=order[0][labs==truth][0];neg=order[0][labs!=truth][0];gaps.append((mat@(P[pos]-P[neg])).cpu().numpy())
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p531.npz',detail=detail,scores=raw,hit=hit,w=w,y=y,obs=obs,err=errs,ranks=ranks,ctrl=controls,rates=rates,checks=checks,idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',time.time()-start,flush=True)