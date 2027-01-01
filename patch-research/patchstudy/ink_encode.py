"""Two interventions on the same RGB query. Preserve all patch histograms."""
from allpatch import AllPatches,load,query_stream,paths
from cr_propose import file_hash
from selcore import *

def mapping():
    perm=np.random.default_rng(42).permutation(1024)
    result=np.stack([perm, np.arange(1024)[::-1]])
    assert np.array_equal(np.sort(result,1),np.broadcast_to(np.arange(1024),result.shape))
    return t.from_numpy(result)

def patches(x):
    return x.reshape(7,32,7,32,3).permute(0,2,1,3,4).reshape(49,1024,3)

def fold(z):
    return z.reshape(-1,7,7,32,32,3).permute(0,1,3,2,4,5).reshape(-1,224,224,3)

class Ordered(AllPatches):
    def __init__(self,vision):
        super().__init__(vision)
        self.maps=mapping().cuda()

    def one(self,rgb):
        if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one RGB sketch')
        v=patches(rgb)
        ink=(255-v).sum((1,2))
        # Two views of just this sketch. Never insert a second sketch.
        views=fold(v[:,self.maps].permute(1,0,2,3))
        h=self.stem(views)
        z=self.L[11].ln_1(h[1:].transpose(0,1))
        p=self.message(t.nn.functional.linear(z,self.wv))
        return p,ink

@t.inference_mode()
def run(model,j):
    _,_,_,files,_=paths('sketchy_'+j)
    import json
    probe=json.loads(Path(f'cr_blank_{j}.json').read_text())
    fname=Path(f'ink_vec{j}.npy')
    assert not fname.exists()
    n=len(files)
    result=np.lib.format.open_memmap(fname,mode='w+',dtype='float32',shape=(n,2,49,512))
    ink=[]
    h=hashlib.sha256()
    i=0
    for vec,I in query_stream(model,files,h):
        assert t.isfinite(vec).all() and (vec.norm(dim=-1)-1).abs().max()<5e-6
        result[i:i+len(vec)]=vec.cpu().numpy()
        ink.append(I.cpu())
        i+=len(vec)
        if i%2048==0:print('encoded',j,i,n,flush=True)
    assert i==n and h.hexdigest()==probe['rgb']
    result.flush()
    counts=t.cat(ink).numpy()
    assert counts.shape==(n,49)
    assert (counts==0).sum()==probe['full']['all']['white'][0]
    inkname=f'ink_mass{j}.npy'
    np.save(inkname,counts)
    save('ink_encode',j,dict(n=n,rgb=h.hexdigest(),white=int((counts==0).sum()),
          vec=file_hash(fname),mass=file_hash(inkname),
          mapping=hashlib.sha256(mapping().numpy().tobytes()).hexdigest()))

if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Ordered(load())
        for j in '12':run(m,j)
    print('DONE')
