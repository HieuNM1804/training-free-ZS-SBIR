import torch as t,numpy as np
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].cuda().double();M=T.mean(0);u=M/M.norm();D=T-M;W=t.linalg.solve(D.T@D,D.T).T
q=np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,len(T));p=t.from_numpy(np.fromfile('posterior_p.bin','<f4').reshape(-1,len(T))).T.contiguous().cuda()
def predict(a):
 y=a.double().log();x=y@W;b=x-(x@u)[:,None]*u;c=(x.norm(dim=-1)/b.norm(dim=-1))[:,None];z=(b@T.T).float();return t.stack([(a.log()*c.float()).softmax(-1),z.softmax(-1),(b*c@T.T).float().softmax(-1)]),c.float()
def transform(a):
 b=predict(a)[0][-1];g=a>1/a.shape[-1]
 def share(mask):
  f=a.double()*mask;return (f*((b.double()*mask).sum(-1,keepdim=True)/f.sum(-1,keepdim=True).clamp_min(1e-100))).float()
 u=share(g);v=share(~g);scores=t.stack([a,b,t.where(g,b,v),t.where(g,u,b),u+v]);assert (scores.sum(-1)-1).abs().max()<1e-5
 return scores
z=np.load('eval.npz');g=t.tensor(z['p']);y=t.tensor(z['q']);l=200 if len(g)==12552 else len(g)
A=[];score=[];label=t.as_tensor(z['w']).long()[y].cuda()
for i in range(0,len(q),512):
 a=t.from_numpy(q[i:i+512].copy()).cuda();b=transform(a)[:3];c=label[i:i+len(a),None];v=c.clamp_min(0)
 diff=(a-a.gather(1,v)).abs().scatter_(1,v,t.inf);other=diff.argmin(1,keepdim=True);assert (v!=other).all()
 def remove(index):
  u=b.clone().scatter_(2,index[None].expand(3,-1,-1),0);u=u/u.double().sum(2,True).float();return t.where((c<0)[None],b,u)
 x=t.cat([b,remove(v),remove(other)]);assert t.isfinite(x).all() and (x.sum(2)-1).abs().max()<1e-5
 score.append(t.stack([v@p for v in x]).cpu())
r=t.arange(1,l+1).float().cuda();pos=0
for s in score:
 h=(g[((s+1)*.5).topk(l).indices]==y[pos:pos+s.shape[1]][None,:,None]).float().cuda();A.append(((h.cumsum(2)*h/r).sum(2)/h.sum(2).clamp_min(1)).cpu());pos+=s.shape[1]
np.savez_compressed('erase331.npz',ap=t.cat(A,1),y=y,label=label.cpu());print(len(q))
