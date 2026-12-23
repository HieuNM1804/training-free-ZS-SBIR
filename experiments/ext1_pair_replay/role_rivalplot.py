"""Generate a self-contained diagnostic chart from aggregate loss attributions."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2]/'docs/results/ext1-pair-replay'


def series():
    names = json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    assert names==sorted(names) and len(set(names))==25
    data = {}
    for suffix,tag in [('', 'R'),('_fixed','fixed'),('_cls','CLS'),('_z','z')]:
        path = d/('role_rivalorder'+suffix+'.npz')
        raw = np.load(path)
        assert raw['mode']==tag and raw['body']==sha256(p.with_name('role_rivalorder.py').read_bytes()).hexdigest()
        a = raw['panel']
        assert a.shape==(2,4,25,25) and a.diagonal(axis1=2,axis2=3).max()==0
        assert np.all(a>=0) and np.all(a.sum(-1)<=1.+1.e-9)
        data[tag] = dict(delta=((a[1]-a[0])*100).round(7).tolist(),sha=sha256(path.read_bytes()).hexdigest())
    return json.dumps(dict(names=names,views=data),separators=(',',':'))


def render():
    return p.with_suffix('.html').read_text(encoding='utf8').replace('@@DATA@@',series())


if __name__=='__main__':
    out = d/'role_rivalplot.html'
    out.write_bytes(render().encode('utf8'))
    print(out.name,len(out.read_bytes()))
