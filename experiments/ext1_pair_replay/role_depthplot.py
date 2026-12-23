"""Standalone interactive Ext-1 figure, derived solely from saved class summaries."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

d = Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'


def series():
    f = d/'role_bindingdepth.npz'
    z = np.load(f)
    a = z['a']
    assert a.shape==(3,25,12,9)
    np.testing.assert_allclose(a.mean(1),z['heads'].mean(2),atol=1.e-10)
    rng = np.random.default_rng(42)
    w = rng.multinomial(25,np.full(25,.04),5000)/25
    output = []
    for j in (1,2):
        delta = a[j]-a[0]
        ci = np.quantile(w@delta[:,:,0],[.025,.975],axis=0)
        terms = delta.mean(0)[:,[3,4,5,6]]
        np.testing.assert_allclose(terms.sum(1),delta.mean(0)[:,2])
        output.append(dict(s=a[0,:,:,0].mean(0).tolist(),p=a[j,:,:,0].mean(0).tolist(),
                           ci=ci.T.tolist(),terms=terms.tolist(),count=(delta[:,:,0]>0).sum(0).tolist()))
    return json.dumps(output),sha256(f.read_bytes()).hexdigest()


def render():
    data,checksum=series()
    source = (Path(__file__).with_suffix('.html')).read_text(encoding='utf8')
    return source.replace('@@data@@',data).replace('@@sha@@',checksum)


if __name__=='__main__':
    f=d/'role_depthplot.html'
    f.write_bytes(render().encode('utf8'))
    print(f.name,len(f.read_bytes()))
