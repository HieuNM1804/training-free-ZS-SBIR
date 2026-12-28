import torch as t,numpy as np
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].cuda().double();M=T.mean(0);u=M/M.norm();D=T-M;W=t.linalg.solve(D.T@D,D.T).T
q=np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,len(T));p=t.from_numpy(np.fromfile('posterior_p.bin','<f4').reshape(-1,len(T))).T.contiguous().cuda()
z=np.load('eval.npz');g=t.tensor(z['p']);y=z['q'];l=200 if len(g)==12552 else len(g);r=t.arange(1,l+1).float().cuda()
o=t.from_numpy(q.copy()).topk(512).indices[:,:32].numpy();h=np.load('factor326.npz')['h'][:,0];src=np.fromfile('side327.bin','u1');assert len(src)==len(y)
J=np.stack([o[:,0],o[:,0],o[:,0],o[np.arange(len(q)),np.random.default_rng(42).integers(32,size=len(q))]],1)
for j in np.unique(y):
 for a in [0,1]:
  f=(src!=a)&(y==j)&(o[:,0]!=h);k=(src==a)&(y==j);assert f.any()
  J[k,0]=np.bincount(o[f,0]).argmax();J[k,1]=np.bincount(h[f]).argmax()
A=[];delta=[];words=t.tensor(z['w'])[y].long().cuda()
for i in range(0,len(y),512):
 sl=slice(i,i+512);a=t.from_numpy(q[sl].copy()).cuda();x=a.double().log()@W;v=x-(x@u)[:,None]*u;v*=x.norm(dim=1,keepdim=True)/v.norm(dim=1,keepdim=True);L=(x@T.T).float();B=(v@T.T).float();b=B.softmax(-1);ii=t.arange(len(a),device='cuda');Y=t.tensor(y[sl]).cuda();jj=t.tensor(J[sl]).cuda();ix=t.cat([jj,words[sl,None].clamp_min(0)],1)
 delta.append(t.stack([w.gather(1,ix) for w in (L,B,a,b,L-L.mean(1,True),B-B.mean(1,True))],1).cpu());out=[]
 def ap(w):
  score=(w@p).cpu();hit=(g[((1+score)*.5).topk(l).indices].cuda()==Y[:,None]).float();out.append(((hit.cumsum(1)*hit/r).sum(1)/hit.sum(1).clamp_min(1)).cpu())
 ap(a);ap(b)
 for j in jj.T:
  d=B.clone();d[ii,j]=L[ii,j];ap(d.softmax(-1));d[ii,j]+=(B-L).mean(1);ap(d.softmax(-1));keep=a[ii,j];w=b*((1-keep)/(1-b[ii,j]).clamp_min(1e-30))[:,None];w[ii,j]=keep;ap(w)
 A.append(t.stack(out,1))
np.savez_compressed('rescue327.npz',ap=t.cat(A),ids=J,side=src,y=y,logits=t.cat(delta));print(len(q))
