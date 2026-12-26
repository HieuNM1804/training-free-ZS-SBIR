"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,compare,permutations,semantic
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P210/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 net.permutations=permutations();net.ln_post.bias.normal_(0,.4)
 b=F.normalize(t.randn(76,512),dim=-1)
 b2=F.normalize(t.randn_like(b),dim=-1); banks=(b,b2)
 r,u=encode(net,rgb,p);q,h=encode(net,rgb[:1],p);z=semantic(u,banks,True);w=semantic(h,banks)
 close=lambda x,y:t.testing.assert_close(x,y,atol=5e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));close(r[:1],q)
 close(z[:1,3],w[:,0]);close(w[:,1],F.normalize(w[:,0].square(),dim=-1))
 assert z.shape==(2,5,128) and (z[:,:,76:]==0).all() and (w[:,:,76:]==0).all()
 close(z.norm(dim=-1),t.ones((2,5)));close(w.norm(dim=-1),t.ones((1,5)))
 score=compare((r,z.transpose(0,1)),(q[0],w[0]));assert score.shape==(24,2)
 close(score[7],(q[0,1]*r[:,5]).sum(-1))
 def root(v,T):return t.softmax(100*(v@T.T),dim=-1).sqrt()
 close(score[8],(root(h[0],b)*root(u[4],b2)).sum(-1))
 m={'D':b,'P':b2}
 for i in [5,*range(9,24)]:
  x,y,j,k='DP00' if i==5 else MODES[i]
  close(score[i],(root(h[int(j)],m[x])*root(u[int(k)],m[y])).sum(-1))
 from partition import split
 v=split(score.T.double().numpy());assert len(v)==26
 for a in ['DD','PP','PD','DP']:
  diff=score[MODES.index(a+'01')]-score[MODES.index(a+'10')]
  np.testing.assert_allclose(v[a+'_asym'],diff.numpy(),atol=1e-6)
 a=t.randn(24,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,24,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, posterior, root, all 16 cells, triplets')
if __name__=='__main__':test()
