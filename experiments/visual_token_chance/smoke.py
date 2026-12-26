"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,compare,permutations,semantic
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P209/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 net.permutations=permutations();net.ln_post.bias.normal_(0,.4)
 b=F.normalize(t.randn(76,512),dim=-1)
 r,u=encode(net,rgb,p);q,h=encode(net,rgb[:1],p);z=semantic(u,b,True);w=semantic(h,b)
 close=lambda x,y:t.testing.assert_close(x,y,atol=5e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));close(r[:1],q)
 close(z[:1,0],w[:,0]);close(w[:,1],F.normalize(w[:,0].square(),dim=-1))
 assert z.size(-1)==128 and (z[:,:,76:]==0).all()
 close(z[:,1,:76].square(),(100*(u[4]@b.T)).softmax(-1))
 close(z.norm(dim=-1),t.ones((2,5)));close(w.norm(dim=-1),t.ones((1,7)))
 score=compare((r,z.transpose(0,1)),(q[0],w[0]));assert score.shape==(22,2)
 for i,(a,j) in enumerate([(0, 1), (2, 1), (0, 2), (2, 2), (3, 1), (4, 1), (3, 2), (4, 2), (3, 3), (4, 3), (5, 1), (6, 1), (3, 4), (4, 4)],8):close(score[i],(z[:,j]*w[0,a]).sum(-1))
 close(score[7],(q[0,1]*r[:,5]).sum(-1))
 from paths import orthogonal
 d=t.randn_like(b);close(b@d.T,orthogonal(b)@orthogonal(d).T)
 for p,a in [(z,1),(w,0)]:
  for i,j in [(a,3),(2,4)]:
   x=p[:,i,:76];center=x-x.mean(1,keepdim=True)
   close(p[:,j,:76],F.normalize(center,dim=-1));close(p[:,j].sum(1),t.zeros(len(p)))
 assert (w[:,:,76:]==0).all()
 for i,j,l in [(5,2,3),(6,0,4)]:
  x=w[:,j,:76];mu=x.mean(1,keepdim=True)
  close(w[:,i,:76],mu+(x-mu).norm(dim=-1,keepdim=True)*w[:,l,:76])
 for i,j,k in [(8,12,16),(9,13,17),(10,14,20),(11,15,21)]:
  a=(0,2,0,2)[i-8];b=(1,1,2,2)[i-8]
  x=w[:,a,:76];y=z[:,b,:76];mu=x.sum()*y.mean(1)
  den=lambda v:(v-v.mean(1,keepdim=True)).norm(dim=-1)
  close(score[i]-mu,score[j]*den(x));close(score[j],score[k]*den(y))
 a=t.randn(22,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,22,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, posterior, root, semantic sides, triplets')
if __name__=='__main__':test()
