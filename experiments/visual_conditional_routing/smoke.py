"""Identity and exact rank checks, CPU synthetic tests. No benchmark input."""
from pathlib import Path
import tarfile, torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare,transfer,without,routes
from path_pairs import MODES,measure

def test():
 t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
 with tarfile.open('ket-qua/anh-anh/P198/visual.tgz') as z:
  v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
  for f in ['paths.py','path_pairs.py','diagnostics.py']:
   assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
 net=v['VisionTransformer'](224,32,768,12,12,512).eval();p=t.randperm(49);rgb=t.randn(2,3,224,224)
 r=encode(net,rgb,p);close=lambda x,y:t.testing.assert_close(x,y,atol=4e-6,rtol=2e-5)
 close(r[:,0],F.normalize(net(rgb),dim=-1));assert r.shape==(2,12,512) and len(PAIRED)==len(MODES)==14
 close(r[:1],encode(net,rgb[:1],p));close(r.norm(dim=-1),t.ones_like(r[:,:,0]))
 assert compare(r,r[0]).shape==(14,2)
 close(r[:,1],r[:,5]);close((r[:,5]*r[:,6]).sum(-1),(r[:,5]*r[:,10]).sum(-1))
 b,c=net.transformer.resblocks[9:11];X=t.randn(1,50,768)
 raw=b(X.transpose(0,1)).transpose(0,1);cond=without(b,X)
 out=routes(c,raw,cond)
 close(out[0][:,1:],c(raw.transpose(0,1)).transpose(0,1)[:,1:])
 unchanged=routes(c,raw,raw[:,None].expand(-1,49,-1,-1))
 for z in unchanged:close(z,out[0])
 for i in [1,19,49]:
  l=b.ln_1(X.transpose(0,1));mask=t.zeros(50,50,dtype=t.bool);mask[:,i]=True
  h=X+b.attn(l,l,l,attn_mask=mask,need_weights=False)[0].transpose(0,1)
  j=h+b.mlp(b.ln_2(h));close(cond[:,i-1],j)
  normal=c.ln_1(raw).transpose(0,1);key=c.ln_1(j).transpose(0,1);key[i]=normal[i]
  y=raw[:,i]+c.attn(normal[i:i+1],key,normal,need_weights=False)[0][0]
  close(out[1][:,i],y+c.mlp(c.ln_2(y)))
 assert (out[0]-out[1]).abs().max()>1e-6
 a=t.randn(14,100).tanh().numpy();l=np.arange(100)%3==0
 z=measure(a,l,0);assert z.shape==(8,14,6);np.testing.assert_allclose(z[3:5].sum(0),z[0],atol=1e-9)
 print('PASS native, one image, native replay, null identity, held-out keys, triplets')
if __name__=='__main__':test()
