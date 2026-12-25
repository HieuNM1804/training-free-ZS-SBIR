"""CPU algebra test only, no evaluation data or model weights required."""
from pathlib import Path
import tarfile,torch as t,numpy as np,torch.nn.functional as F
from paths import encode,PAIRED,compare
from path_pairs import MODES,measure

def check():
    t.set_num_threads(2);t.manual_seed(42);t.set_grad_enabled(False)
    with tarfile.open('ket-qua/anh-anh/P144/visual.tgz') as z:
        v={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),v)
        for f in ['paths.py','path_pairs.py','diagnostics.py']:
            assert (Path(__file__).parent/f).read_bytes()==z.extractfile('image/experiments/one_sketch/'+f).read()
    net=v['VisionTransformer'](224,32,768,12,12,512).eval();net.class_embedding.normal_(0,.04);net.positional_embedding.normal_(0,.04);net.proj.normal_(0,.04);p=t.randperm(49);x=t.randn(2,3,224,224)
    r=encode(net,x,p);t.testing.assert_close(r[:,0],F.normalize(net(x),dim=-1),rtol=2e-5,atol=3e-6)
    assert r.shape==(2,18,512) and len(PAIRED)==len(MODES)==20
    t.testing.assert_close(r[:1],encode(net,x[:1],p),atol=4e-6,rtol=2e-5)
    t.testing.assert_close(r.norm(dim=-1),t.ones_like(r[:,:,0]),atol=1e-6,rtol=0)
    assert compare(r,r[0]).shape==(20,2)
    b=net.transformer.resblocks[9];b.attn.out_proj.weight.zero_();b.attn.out_proj.bias.zero_()
    e=encode(net,x,p)
    for i,j in [(1,6),(1,5),(1,7),(10,14),(10,15),(0,17),(8,16)]:t.testing.assert_close(e[:,i],e[:,j],atol=3e-6,rtol=1e-5)
    a=t.randn(20,100).tanh().numpy();l=np.arange(100)%3==0
    z=measure(a,l,0);assert z.shape==(9,20,6)
    np.testing.assert_allclose(z[4:8].sum(0),z[1],atol=1e-9)
    print('PASS synthetic invariants, no benchmark scores')
if __name__=='__main__':check()

