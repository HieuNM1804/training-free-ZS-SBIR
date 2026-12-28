import torch as t,numpy as np
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].cuda().double();M=T.mean(0);u=M/M.norm();D=T-M;W=t.linalg.solve(D.T@D,D.T).T
q=np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,len(T));p=t.from_numpy(np.fromfile('posterior_p.bin','<f4').reshape(-1,len(T))).T.contiguous().cuda()
def predict(a):
 y=a.double().log();x=y@W;b=x-(x@u)[:,None]*u;c=(x.norm(dim=-1)/b.norm(dim=-1))[:,None];z=(b@T.T).float();return t.stack([(a.log()*c.float()).softmax(-1),z.softmax(-1),(b*c@T.T).float().softmax(-1)]),c.float()
A=[];J=[];score=[]
x=t.cat([t.from_numpy(q[i:i+512].copy()).cuda().double().log()@W for i in range(0,len(q),512)])
h=x@u;v=x-h[:,None]*u;c=x.norm(dim=1)/v.norm(dim=1);idx=np.random.default_rng(42).permutation(len(q));perm=np.empty_like(idx);perm[idx]=np.roll(idx,1);assert np.all(perm!=np.arange(len(q)))
H=t.stack([h,h[perm],h.mean().expand_as(h)]);C=t.stack([c,c[perm],c.mean().expand_as(c)])
for i in range(0,len(q),512):
 sl=slice(i,i+512);a=t.from_numpy(q[sl].copy()).cuda();b=t.stack([(((x[sl]-j[sl,None]*u)*m[sl,None])@T.T).float().softmax(-1) for j,m in zip(H,C)])
 J.append(b.topk(32).indices.cpu().numpy().astype('u2'));score.append(t.stack([a@p]+[v@p for v in b]).cpu())
z=np.load('eval.npz');g=t.tensor(z['p']);y=t.tensor(z['q']);l=200 if len(g)==12552 else len(g);r=t.arange(1,l+1).float().cuda();pos=0
for s in score:
 h=(g[((s+1)*.5).topk(l).indices]==y[pos:pos+s.shape[1]][None,:,None]).float().cuda();A.append(((h.cumsum(2)*h/r).sum(2)/h.sum(2).clamp_min(1)).cpu());pos+=s.shape[1]
np.savez_compressed('permutation337.npz',ap=t.cat(A,1),y=y,h=np.concatenate(J,1),value=H[0].cpu(),scale=c.cpu(),perm=perm);print(len(q))
