"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,column_effect
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P182/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,11,512) and len(PAIRED)==len(MODES)==13
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(13,2)
 x=t.randn(3,49,32);a=t.randn_like(x);A=t.randn(32,32);b=t.randn(32)
 for fun in (lambda u:u@A+b,lambda u:F.gelu(u@A+b)):
  new=column_effect(x,a,fun(x),lambda y,z:fun(y+z)); brute=t.stack([(fun(x+a[:,i:i+1])-fun(x)).mean(1)for i in range(49)],1)
  close(new,brute);close(new[:,p],column_effect(x[:,p],a[:,p],fun(x[:,p]),lambda y,z:fun(y+z)))
  if not fun(2*x).isnan().any():close(0*new,column_effect(x,0*a,fun(x),lambda y,z:fun(y+z)))
 close(column_effect(x,a,x@A+b,lambda y,z:(y+z)@A+b),a@A)
 close(r[:,3],r[:,7]);close(r[:,6],encode(net,rgb,t.arange(49))[:,6]);close(r[:,6],encode(net,rgb,t.arange(49))[:,8])
 a=t.randn(13,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,13,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, affine, permutation, brute, zero, triplets')
if __name__=='__main__':test()
