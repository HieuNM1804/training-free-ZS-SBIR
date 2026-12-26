"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,compare,permutations,semantic
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P207/visual.tgz') as z:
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
 close(z[:,1,:76].square(),(100*(u[2]@b.T)).softmax(-1))
 close(z.norm(dim=-1),t.ones((2,5)));close(w.norm(dim=-1),t.ones((1,5)))
 score=compare((r,z.transpose(0,1)),(q[0],w[0]));assert score.shape==(20,2)
 names=dict(zip(MODES,score));vis=lambda i,j:(q[0,i]*r[:,j]).sum(-1)
 for name,i,j in [('CLIP',0,0),('NativeQOff',6,0),('NativePOff',0,6),('NativeOff',6,6),('VisualPL',1,7),('VisualCross',1,5)]:
  close(names[name],vis(i,j))
 for name,i,j in [('Best202',0,1),('SketchOn',2,1),('Reverse',2,2),('PhotoNoL',0,2),('TextNative',3,3),('TextQOff',4,3),('TextPOff',3,4),('TextOff',4,4)]:
  close(names[name],(z[:,j]*w[0,i]).sum(-1))
 net.ln_post.bias.zero_()
 close(r[:,6],F.normalize(net(rgb),dim=-1))
 t0,h0=encode(net,rgb,p)
 close(t0[:,0],r[:,6]);close(h0[1],u[0]);close(h0[2],u[3])
 assert (r[:,6]-r[:,0]).abs().max()>.0001
 from diagnostics import PAIRS
 assert len(PAIRS)==len(set(PAIRS))
 a=t.randn(20,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,20,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, posterior, root, semantic sides, triplets')
if __name__=='__main__':test()
