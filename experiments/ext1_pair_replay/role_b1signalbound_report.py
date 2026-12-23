"""In-sample ceilings only. Labels can select among paths inside a cell, never retrieve."""
from itertools import product
from .role_readspread_report import d,np,W


def ceiling(v,key):
    n = len(v)
    _,idx,count = np.unique(np.column_stack(key),axis=0,return_inverse=True,return_counts=True)
    idx = idx.reshape(-1)
    sums = np.zeros((len(count),*v.shape[1:]))
    np.add.at(sums,idx,v)
    best = sums.max(1)
    assert count.sum()==n
    return best.sum(0),len(count),int((count==1).sum())


def test():
    rng = np.random.default_rng(42)
    for _ in range(12):
        x = rng.random((15,4,2))
        y = rng.integers(3,size=15)
        got = ceiling(x,[y])[0]
        ref = np.stack([x[np.arange(len(y)),np.array(a)[y]].sum(0)
                        for a in product(range(4),repeat=3)]).max(0)
        np.testing.assert_allclose(got,ref,rtol=0,atol=1.e-12)


def run(j):
    import json
    f = np.load(d/('role_b1penult'+('_w' if j else '')+'.npz'))
    a = np.load(d/'role_b1atoms.npz')
    np.testing.assert_array_equal(f['g'],a['g'])
    np.testing.assert_array_equal(f['src'],a['src'])
    y = f['g'][f['src']]
    n = np.bincount(y)
    old,new = f['top'][4:6]
    words = json.loads((d.parents[2]/'baselines/text601_k8_sum/words.json').read_bytes())
    for tag,key in [('11A',old),('11M',new),('12M',f['top'][3])]:
        cnt = np.bincount(key,minlength=601)
        assert len(words)==len(cnt)==601
        i = int(cnt.argmax())
        print(tag,'names used, top word/count/rate, collision',int((cnt>0).sum()),words[i],int(cnt[i]),
              round(100.*cnt[i]/cnt.sum(),5),round(float((cnt**2).sum())/cnt.sum()**2,6))
    delta = a['atoms'][j*3,y,new,0]-a['atoms'][j*3,y,old,0]
    v = f['values'][:,:,[0,2]].astype(float).transpose(1,0,2)
    base = v[:,-1].sum(0)
    oracle = v.max(1).sum(0)
    print('W' if j else 'B1','base, oracle',(100*base/len(y)).round(6),(100*oracle/len(y)).round(6))
    change = (old!=new).astype(int)
    sign = np.sign(delta).astype(int)
    table = [('change',[change]),('sign',[sign]),('IDs',[old,new]),('class',[y]),
             ('class-change',[y,change]),('class-sign',[y,sign]),('class-IDs',[y,old,new])]
    vals = {}
    for label,features in table:
        out,k,s = ceiling(v,features)
        vals[label] = out
        assert np.all(out>=base-1.e-7) and np.all(out<=oracle+1.e-7)
        print(label,k,s,'score',(100*out/len(y)).round(5),'gain',(100*(out-base)/len(y)).round(5))
        if label.startswith('class'):
            by = np.stack([ceiling(v[y==c],[z[y==c] for z in features])[0]-v[y==c,-1].sum(0)
                           for c in range(25)])
            np.testing.assert_allclose(by.sum(0),out-base,rtol=0,atol=1.e-6)
            sample = 100*(W@by)/(W@n)[:,None]
            print('paired gain intervals',np.quantile(sample[1:],[.025,.975],axis=0).round(5).tolist())
    for a,b in [('change','IDs'),('sign','class-sign'),('class','class-sign'),('class','class-change')]:
        assert (vals[b]+1.e-7>=vals[a]).all()
    assert all((vals['class-IDs']+1.e-7>=a).all() for a in vals.values())


if __name__=='__main__':
    test()
    run(0)
    run(1)
