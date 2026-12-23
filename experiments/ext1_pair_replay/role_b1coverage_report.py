"""Post-hoc spelling and group omission checks using existing evaluator outputs."""
import json
from .role_readspread_report import d,p,np,sha


def summary(tag,delta,n,mask):
    k = int(mask.sum())
    assert k>0
    scores = delta[mask]
    counts = n[mask]
    mean = 100*scores.sum(0)/counts.sum()
    print(tag,'classes / queries',k,int(counts.sum()),'delta',mean.round(5),'positive',(scores>0).sum(0))
    if k>1:
        boot = np.random.default_rng(42).multinomial(k,np.ones(k)/k,5000)
        result = 100*(boot@scores)/(boot@counts)[:,None]
        print('CI95',np.quantile(result,[.025,.975],axis=0).round(5).tolist())


def main():
    f = np.load(d/'role_conditioned.npz')
    old = np.load(d/'role_metricshift.npz')
    n = old['n']
    annot = d/'role_b1coverage.json'
    assert sha(annot)=='8119293384855024b35671f2f82b0137e69f16e4cb39ebc67b2cce2bb8431fa9'
    a = json.loads(annot.read_bytes())
    names = json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    names = [s.lower().replace('_',' ') for s in names]
    assert len(set(names))==len(names)==25 and sorted(names)==sorted(a['indices'])
    path = d.parents[2]/'baselines/text601_k8_sum/words.json'
    assert a['words']==sha(path) and a['tokenizer_indices']==sha(p.with_name('native_ids.npy'))
    assert a['archive']==sha(d/'role_conditioned.npz')
    assert f['code']==sha(p.with_name('role_conditioned.py')) and f['err']<1.e-6
    assert old['tags'][2]=='product' and old['tags'][5]=='z'
    for key in ['n','ev','ref']:
        np.testing.assert_array_equal(old[key],f[key])
    original = json.loads(path.read_bytes())
    index = np.array([a['indices'][s] for s in names])
    inside = np.array([s in original for s in names])
    added = index>=601
    absent = index<0
    np.testing.assert_array_equal(inside,(index>=0)&(index<601))
    assert (inside.sum(),added.sum(),absent.sum())==(18,6,1)
    rng = np.random.default_rng(42)
    ids = np.r_[rng.permutation(601)%8,rng.permutation(32520)%8]
    np.testing.assert_array_equal(ids,f['ids'])
    v = f['sums'].reshape(2,9,25,4)[1]
    np.testing.assert_array_equal(v[0],old['sums'][5])
    delta = (v[0]-old['sums'][2])[:,[0,2]]
    top = np.argsort(delta[:,0],kind='stable')[-3:][::-1]
    print('three largest contributions by query count',[(names[i],int(n[i])) for i in top])
    print('contribution pp',round(100*delta[top,0].sum()/n.sum(),6))
    print('all and @200')
    for tag,mask in [('old exact',inside),('all outside',~inside),('added exact',added),('no exact',absent)]:
        summary(tag,delta,n,mask)
        z = 100*old['sums'][[2,5]][:,mask][:,:,[0,2]].sum(1)/n[mask].sum()
        print('product and z',z.round(5).tolist())
    print('exploratory references by exact-name availability')
    for tag,mask in [('old',inside),('new',added),('unavailable',absent)]:
        print(tag,'B1 W0 product U h z',np.round(100*old['sums'][:,mask,0].sum(1)/n[mask].sum(),5))
        for index0 in (0,1,3,4):
            contrast = (v[0]-old['sums'][index0])[:,[0,2]]
            summary(tag+' z vs '+str(old['tags'][index0]),contrast,n,mask)
    j = np.where(added)[0]
    group = ids[index[j]]
    m = v[1+group,j]
    other = (v[1:,j].sum(0)-m)/7
    flat = np.zeros_like(delta)
    print('added-only group, omitted panel id, rank by damage from 1 to 8, delta full omitted other and other-omitted')
    for k,i in enumerate(j):
        scores = v[1:,i,0]
        pos = 1+int((scores<m[k,0]).sum())
        row = np.array([v[0,i,0],m[k,0],other[k,0]])-old['sums'][2,i,0]
        print(names[i],int(group[k]),pos,(100*np.r_[row,row[2]-row[1]]/n[i]).round(5))
    for name,mat in [('name group omitted vs product',m-old['sums'][2,j]),
                     ('other group omitted vs product',other-old['sums'][2,j]),
                     ('other minus name panel',other-m)]:
        flat[j] = mat[:,[0,2]]
        summary(name,flat,n,added)
    print('source-dependent name check')
    b = np.load(d/'refine_pivotal.npz')
    assert b['code']==sha(p.with_name('refine_pivotal.py')) and b['ref']==old['ref']
    ns = np.load(d/'native_support.npz')
    y = ns['g'][ns['s']]
    np.testing.assert_array_equal(np.bincount(y),n)
    arr = b['x'][:,:,0].astype(float)
    np.testing.assert_allclose(np.bincount(y,arr[:,0]),v[0,:,0],rtol=0,atol=.0001)
    match = b['idx'][:,0]==index[y]
    print('added label, top share, mean AP loss from removing dominant name only when same spelling, remaining gain vs product')
    for i in j:
        use = y==i
        lost = 100*(match*(arr[:,0]-arr[:,1]))[use].mean()
        print(names[i],round(100*match[use].mean(),5),round(lost,5),round(100*delta[i,0]/n[i]-lost,5))


if __name__=='__main__':
    main()
