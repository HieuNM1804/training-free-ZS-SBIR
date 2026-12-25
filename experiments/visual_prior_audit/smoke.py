"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P148/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,16,512) and len(PAIRED)==len(MODES)==24
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(24,2)
 close(r[:,0],r[:,15]);close(r[:,5],r[:,6])
 seq=net.conv1(rgb).flatten(2).transpose(1,2)
 seq=net.ln_pre(t.cat([net.class_embedding.expand(len(seq),1,-1),seq],1)+net.positional_embedding).transpose(0,1)
 for b in net.transformer.resblocks[:-1]:seq=b(seq)
 b=net.transformer.resblocks[-1];z=b.ln_1(seq);mask=t.zeros(50,50);mask[0,0]=-t.inf
 out=seq+b.attn(z,z,z,attn_mask=mask,need_weights=False)[0];out=out+b.mlp(b.ln_2(out))
 close(F.normalize(net.ln_post(out[0])@net.proj,dim=-1),r[:,6])
 a=t.randn(24,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,24,6);np.testing.assert_allclose(z[2:5].sum(0),z[0],atol=1e-9)
 print('PASS native, AR vs independent mask, batch, loss accounting')
if __name__=='__main__':test()
