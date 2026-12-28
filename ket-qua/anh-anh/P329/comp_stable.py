import torch as t,numpy as np
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].cuda().double();M=T.mean(0);u=M/M.norm();D=T-M;W=t.linalg.solve(D.T@D,D.T).T
q=np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,len(T));p=t.from_numpy(np.fromfile('posterior_p.bin','<f4').reshape(-1,len(T))).T.contiguous().cuda()
def predict(a):
 y=a.double().log();x=y@W;b=x-(x@u)[:,None]*u;c=(x.norm(dim=-1)/b.norm(dim=-1))[:,None];z=(b@T.T).float();return t.stack([(a.log()*c.float()).softmax(-1),z.softmax(-1),(b*c@T.T).float().softmax(-1)]),c.float()
A=[];J=[];score=[]
for i in range(0,len(q),512):
 a=t.from_numpy(q[i:i+512].copy()).cuda();b=predict(a)[0][-1];j=t.stack([(b-a).argmax(1),b.argmax(1),(a-b).argmax(1)],1);J.append(j.cpu());out=[a@p,b@p];ii=t.arange(len(b),device='cuda')
 for h in j.T:
  w=b.double();w[ii,h]=0;w*=((1-a[ii,h].double())/w.sum(1))[:,None];w[ii,h]=a[ii,h].double();w=w.float();assert (w.sum(1)-1).abs().max()<1.e-5;out.append(w@p)
 score.append(t.stack(out).cpu())
z=np.load('eval.npz');g=t.tensor(z['p']);y=t.tensor(z['q']);l=200 if len(g)==12552 else len(g);r=t.arange(1,l+1).float().cuda();pos=0
for s in score:
 h=(g[((s+1)*.5).topk(l).indices]==y[pos:pos+s.shape[1]][None,:,None]).float().cuda();A.append(((h.cumsum(2)*h/r).sum(2)/h.sum(2).clamp_min(1)).cpu());pos+=s.shape[1]
np.savez_compressed('comp329b.npz',ap=t.cat(A,1),y=y,h=t.cat(J));print(len(q))
