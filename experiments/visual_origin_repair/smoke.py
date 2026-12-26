"""Native, folding and single-query checks, CPU synthetic tests. No benchmark input."""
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
 with tarfile.open('ket-qua/anh-anh/P223/visual.tgz') as z:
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
 close(z[:,1,:76].square(),(100*(u[1]@b.T)).softmax(-1))
 close(z.norm(dim=-1),t.ones((2,3)));close(w.norm(dim=-1),t.ones((1,5)))
 score=compare((r,z.transpose(0,1)),(q[0],w[0]));assert score.shape==(20,2)
 for i,(a,j) in enumerate([(0,1),(2,1),(2,0),(0,2),(2,2),(3,1),(4,1)],8):close(score[i],(z[:,j]*w[0,a]).sum(-1))
 for i,(a,j) in enumerate([(6,1),(1,6),(6,6),(6,0),(1,0)],15):close(score[i],(r[:,j]*q[0,a]).sum(-1))
 close(score[7],(q[0,1]*r[:,5]).sum(-1));close(q[:,6],q[:,1])
 blk=net.transformer.resblocks[-1];ln=blk.ln_1;att=blk.attn
 ln.bias.normal_(0,.1);att.in_proj_bias.normal_(0,.04);att.out_proj.bias.normal_(0,.04)
 orig,fo=encode(net,rgb,p);close(orig[:,0],F.normalize(net(rgb),dim=-1))
 att.in_proj_bias.add_(att.in_proj_weight@ln.bias);ln.bias.zero_()
 folded,ff=encode(net,rgb,p);close(folded[:,[0,5,6]],orig[:,[0,5,6]])
 close(folded[:,1],orig[:,6]);close(ff[3],fo[3]);assert (orig[:,6]-orig[:,1]).norm()>.001
 perm=t.tensor([1,0]);close(compare((r[perm],z[perm].transpose(0,1)),(q[0],w[0])),score[:,perm])
 for n in [128,32875]:
  table=F.normalize(t.randn(n,512),dim=-1);y=semantic(fo,table,True);x=semantic(tuple(i[:1] for i in fo),table)
  assert t.isfinite(compare((orig,y.transpose(0,1)),(orig[0],x[0]))).all()
  close(y[0,2],x[0,2]);close(x.norm(dim=-1),t.ones((1,5)))
 assert t.isfinite(score).all()
 a=t.randn(20,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,20,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, posterior, root, semantic sides, triplets')
if __name__=='__main__':test()
