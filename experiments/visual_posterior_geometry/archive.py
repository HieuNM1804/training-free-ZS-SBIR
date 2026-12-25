"""Historical comparisons. Never called by the model or the evaluator."""
from report import load,Bootstrap,write,D,sha,tarfile,np,io

def compare_archive():
    m,z=load();bs=Bootstrap(z['class_ids']);q=z['sketches']
    path=D.parents[1]/'side-fp49-b1-z/paired.tgz'
    digest=sha(path.read_bytes())
    assert digest=='f5f4d9354671066c1337485a665c7e7aa5881f0dddc10b1d5f0fcc0fc0c1320b'
    old=np.zeros((len(q),9))
    with tarfile.open(path) as t:
        for j in (0,1):
            with np.load(io.BytesIO(t.extractfile(f'{j}/paired.npz').read())) as p:
                for key in ('class_ids','sketches'):
                    np.testing.assert_array_equal(z[key][j::2],p[key])
                old[j::2]=p['AP']
                if j==0:names=p['modes'].tolist()
                assert p['modes'].tolist()==names
    comps={}
    for x,y in [('CLIP','CLIP'),('FP','FP_vector'),('Route','FP_route'),('Root','Z_route'),('Unit','Z_route'),('UnitFP','Z_vector')]:
        u=100*z['ap_all'][:,m['modes'].index(x)].astype(float)
        v=100*old[:,names.index(y)]
        comps[x+'-'+y]=dict(current=u.mean(),archived=v.mean(),nonzero=int((u!=v).sum()),
            max_abs=np.abs(u-v).max(),delta=bs.ci(bs.total(u-v)))
    write('geometry.json',dict(scope='historical only',sha=digest,n=len(q),contrasts=comps))
if __name__=='__main__':compare_archive()
