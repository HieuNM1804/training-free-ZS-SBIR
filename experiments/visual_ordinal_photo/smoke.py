"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,compare,permutations,semantic
from path_pairs import MODES,measure

def test():
 from paths import IDBITS,IDSHA
 import base64,hashlib
 ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
 assert len(ids)==32875 and hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA=='22e4f24767b88e589f5a73ec4f0cc20f77cb342944b4ac068d171bd99ac6111c'
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P217/visual.tgz') as z:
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
 close(z.norm(dim=-1),t.ones((2,5)));close(w.norm(dim=-1),t.ones((1,5)))
 score=compare((r,z.transpose(0,1)),(q[0],w[0]));assert score.shape==(20,2)
 for i,(a,j) in enumerate([(0, 1), (0, 2), (0, 3), (0, 4), (2, 1), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 3), (4, 4)],8):close(score[i],(z[:,j]*w[0,a]).sum(-1))
 close(score[7],(q[0,1]*r[:,5]).sum(-1))
 from paths import ranks, union_size, winners
 import itertools, math
 for n in (1,2,3,7,8,9,15,17,63,64,76,511,1025,32875):
  x=t.randn(2,n);y=t.randn(2,n);ra,rb=ranks(x),ranks(y)
  m=union_size(ra,rb);assert t.equal(m,union_size(rb,ra))
  assert t.equal(union_size(ra,ra),ra) and t.equal(union_size(ra,n-1-ra),t.full_like(ra,n-1))
  for j in (range(n) if n<513 else [0,1,n//2,n-1]):
   cnt=((ra<ra[:,j,None])|(rb<rb[:,j,None])).sum(1)
   assert t.equal(m[:,j],cnt)
  assert t.equal(ranks(t.ones_like(x)),t.arange(n).expand_as(ra))
 for n in range(2,8):
  # Summation over all subsets with a uniform cardinality, including empty.
  ra=t.randperm(n);rb=t.randperm(n);mass=t.zeros(n,dtype=t.float64)
  for l in range(1,n+1):
   for ids in itertools.combinations(range(n),l):
    j=min(ids,key=lambda j:int(ra[j]));k=min(ids,key=lambda j:int(rb[j]))
    if j==k:mass[j]+=1/((n+1)*math.comb(n,l))
  m=union_size(ra[None],rb[None])[0].double()
  close(mass,1/((1+m)*(2+m)));close(winners(m),F.normalize(mass.float().sqrt(),dim=0))
 from paths import cone,transplant,orthogonal
 for n in (1,2,7,128,511,32875):
  i=t.arange(n).expand(2,-1);k=(i+1).double()
  expected=(k.sqrt()-(k-1).sqrt())
  close(cone(i),F.normalize(expected,dim=-1).float())
  close(cone(i)[0].double().cumsum(0)/k[0].sqrt(),t.full_like(k[0],float(cone(i)[0,0])))
  for fun in (cone,winners):
   a=fun(i);idx=t.randperm(n);close(fun(i[:,idx]),a[:,idx]);assert (a[:,:-1]>=a[:,1:]).all()
   close(a.norm(dim=-1),t.ones(2))
   assert t.equal(fun(i[:1]),a[:1])
 base=100*(u[0]@b.T);route=100*(u[4]@b.T)
 rb=ranks(route);profile=transplant(route,winners(union_size(ranks(base),rb)))
 close(z[:,2,:76],profile);close(z[:,3,:76],winners(rb));close(z[:,4,:76],cone(rb))
 for x in (w[:,3],w[:,4]):
  close(x.sum(-1),t.zeros(1));assert not x[:,76:].any()
 for j in (3,4):
  for a,ac in [(0,3),(2,4)]:
   p=z[:,j];x=w[0,a];xn=w[0,ac];y=x[:76]-x[:76].mean()
   close(p@x,x[:76].mean()*p.sum(-1)+y.norm()*(p@xn))
 assert t.isfinite(score).all()
 a=t.randn(20,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,20,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, posterior, root, semantic sides, triplets')
if __name__=='__main__':test()
