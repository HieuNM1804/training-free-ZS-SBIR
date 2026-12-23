"""Build an offline walkthrough from saved Ext-1 evidence. No model or ranking run."""
from base64 import b64encode
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np


P = Path(__file__).resolve().parent
D = P.parents[1]/'docs/results/ext1-pair-replay'


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def raw(a):
    return b64encode(a.tobytes(order='C')).decode('ascii')


def payload():
    # Reuse the same CLIP vocabulary reconstruction as the post-ranking coverage audit.
    with contextlib.redirect_stdout(io.StringIO()):
        from .role_conditioned_report import vocab,names
    assert len(vocab)==len(set(vocab))==33121
    path = D/'role_zexample.npz'
    assert sha(path)=='5e4c05ad9eb3412a2094608218fc15e5338e4194b848a092c625d0ae4c7ead20'
    f,ref = np.load(path),np.load(D/'native_support.npz')
    for key,name in [('code','role_zexample'),('module','refine_measure'),('inv','role_b1inverse'),('b1','paired_rivals')]:
        assert f[key]==sha(P/(name+'.py'))
    assert f['ev']==sha(P.parents[1]/'tf_sbir/metrics.py')
    for key in ('cache','ck','gpu'):
        assert f[key]==ref[key]
    assert f['seed']==42 and len(ref['g'])==17100
    assert np.array_equal(np.char.replace(np.char.lower(f['names']),'_',' '),names)
    idx = f['queries']
    z = np.load(D/'refine_measure.npz')['x']
    for key,orig in [('Z',z),('B',ref['B'])]:
        np.testing.assert_allclose(f[key],orig[idx,:2],rtol=0,atol=3.e-7)
    labels = ref['g'][ref['s']]
    records = []
    for h,j in enumerate(idx):
        rows = np.flatnonzero(labels==labels[j])
        ap = z[rows,0]
        assert j==rows[np.argmin(abs(ap-np.median(ap)))]
        def get(k):
            return f[k+str(h)]
        ids = get('ids')
        assert ids[2]==ref['s'][j] and get('ranks')[1,3]==1
        assert min(get('ranks')[0,:2])==1 and get('labels')[0]==labels[j]!=get('labels')[1]
        np.testing.assert_array_equal(get('labels'),ref['g'][ids])
        assert get('rgb').shape==(5,224,224,3) and get('rgb').dtype==np.uint8
        assert get('logits').shape==(5,33121) and get('logits').dtype==np.dtype('<f4')
        np.testing.assert_allclose(get('scores')[0],get('prod'),rtol=1.e-4,atol=1.e-9)
        bp = f['b1p'][h]
        assert abs(bp.sum()-1)<1.e-8
        records.append(dict(query=int(j),category=str(names[labels[j]]),ids=ids.tolist(),
            labels=names[get('labels')].tolist(),ranks=get('ranks').tolist(),
            scores=get('scores').tolist(),products=get('prod').tolist(),
            aps=[float(f[method][h,0]) for method in ('Z','B')],
            rgb=[raw(a) for a in get('rgb')],logits=[raw(a) for a in get('logits')],
            btop=[[vocab[i],float(bp[i])] for i in bp.argsort()[:-4:-1]]))
    assert [r['category'] for r in records]==['windmill','horse','ray']
    return dict(cases=records,words=vocab,sha=sha(path))


def render():
    data = json.dumps(payload(),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    html = (P/'role_zexample_template.html').read_text(encoding='utf8')
    assert html.count('<!--payload-->')==1
    return html.replace('<!--payload-->',data.replace('<',r'\u003c')).encode('utf8')


if __name__=='__main__':
    dest = D/'role_zexample.html'
    dest.write_bytes(render())
    print(dest.name,dest.stat().st_size,sha(dest))
