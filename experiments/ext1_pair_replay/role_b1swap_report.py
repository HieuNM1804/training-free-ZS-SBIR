"""Measure the comparison contribution that cannot be encoded by one value per name."""
from .role_readspread_report import d,p,sha,np,W
from .role_contrast_report import effect


def read(part):
    stem = 'role_b1swap'+('_ctrl' if part else '')
    path = d/(stem+'.npz')
    f = np.load(path)
    old = np.load(d/'role_b1shape.npz')
    for k in ('src','g','inv','ec','nt','ck','ref','evaluator','cache','gpu'):
        np.testing.assert_array_equal(f[k],old[k])
    assert f['code']==sha(p.with_name(stem+'.py')) and f['body']==sha(p.with_name('role_b1swap.py'))
    assert f['part']==part and f['errors'].max()<1.e-6
    assert f['proof'].max()<1.e-8 and f['checks'].max()<1.e-8
    assert np.min(f['rem'])>=-1.e-8 and np.max(f['rem'])<=1+1.e-8
    print(stem,sha(path),f['gpu'],'peak GB',round(float(f['memory'])/1.e9,4),'proof',
          f['proof'].max(),f['checks'].max(),'evaluator',f['errors'].max())
    return f


def main():
    a,b = read(0),read(1)
    np.testing.assert_allclose(a['rem'],b['rem'],atol=1.e-9,rtol=0)
    tags = list(a['tags'])+list(b['tags'])
    assert tags==['swap','project','root']
    print('remaining squared norm in percent, min median mean max, sketch photo')
    print((a['rem']*100).round(6))
    y = a['g'][a['src']]
    n = np.bincount(y)
    values = np.concatenate([a['values'],b['values']]).astype(float)
    assert values.shape==(3,14179,4) and values.min()>=0 and values.max()<=1.000001
    sums = np.stack([np.column_stack([np.bincount(y,v) for v in row.T]) for row in values])
    print('mAP P100 mAP200 P200 empty')
    for k,arr,v in zip(tags,sums,values):
        print(k,(100*arr.sum(0)/len(y)).round(6),int((v[:,2]==0).sum()))
    old = np.load(d/'role_metricshift.npz')
    assert list(old['tags'])==['B1','W0','product','U','h','z']
    np.testing.assert_array_equal(n,old['n'])
    for k in (0,1,2,5):
        name = old['tags'][k]
        print(name,(100*old['sums'][k].sum(0)/len(y)).round(6))
        effect('swap minus '+name,sums[0]-old['sums'][k],n)
    for j in (1,2):
        effect('swap minus '+tags[j],sums[0]-sums[j],n)
        delta = values[0,:,0]-values[j,:,0]
        print('query wins, tied, losses, mean absolute change',
              int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum()),round(100*np.mean(abs(delta)),5))
    print('oracle either swap or W0 for each sketch')
    ref = np.load(d/'role_b1interfere_ctrl.npz')['values'][3]
    np.testing.assert_allclose(np.bincount(y,ref[:,0]),old['sums'][1,:,0],atol=1.e-6,rtol=0)
    gain = (values[0]-ref).clip(min=0)
    effect('upper gain vs W0',np.column_stack([np.bincount(y,v) for v in gain.T]),n)


if __name__=='__main__':
    main()
