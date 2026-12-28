import torch as t,numpy as np
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].cpu().double();q=np.memmap('posterior_q.bin',dtype='<f4',mode='r').reshape(-1,32875)
H=t.linalg.qr(t.eye(32,dtype=t.float64)[:,:31]-1/32).Q
@t.inference_mode()
def one(x,check=False):
 a,i=x.topk(512);i=i[:32];y=a[:32].double().log();X=T[i];g=X@X.T;P=H@t.linalg.solve(H.T@g@H,H.T);L=P@y;d=P.diag().sqrt();s=L/d
 if check:
  assert P.sum(0).abs().max()<1.e-7
  for j in [0,15,31]:
   keep=t.arange(32)!=j;v=X[keep];u=y[keep];b=t.linalg.lstsq((v[1:]-v[0]).T,X[j]-v[0]).solution;z=(y[j]-u[0]-(u[1:]-u[0])@b)/(X[j]-v[0]-b@(v[1:]-v[0])).norm();assert abs(z-s[j])<1.e-6
 return i.int(),s.float()
w=[one(t.from_numpy(row.copy()),j%1000==0) for j,row in enumerate(q)];i,s=map(t.stack,zip(*w));np.savez_compressed('affine314.npz',h=i.numpy().astype('u2'),s=s.numpy());print(len(i))
