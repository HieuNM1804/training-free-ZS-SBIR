"""Post-score 2x2 comparison of the mean and deviations of the block 11 update."""
from report import D, read, write, load, Bootstrap, sha, np

def components(meta,z):
    prior=D.parent/'P144'
    src=read(D.parent/'P188/source.json')
    val=read(prior/'validation.json')
    assert sha((prior/'validation.json').read_bytes())==src['validation']
    bs=Bootstrap(z['class_ids'])
    R=np.asarray(src['gallery'])[bs.y]
    fields=['ap_all','ap200','ap1001_end','hits200']
    def one(m,d,k):
        j=m['modes'].index(k)
        pair=d['pair_changes'][:,m['pairs'].index([j,0])]
        return np.column_stack([d[name][:,j].astype(float)*(1 if name=='hits200' else 100) for name in fields]+[100.*(pair[:,0]-pair[:,1])])
    none=np.zeros((len(R),5));seen=np.zeros(len(R),bool)
    for dev in (0,1):
        files=sorted((prior/'segments'/str(dev)).glob('*.json'))
        hashes=val['shards'][dev]['segments']
        assert len(files)==len(hashes)==71
        for ptr,h in zip(files,hashes):
            m=read(ptr);f=ptr.with_suffix('.npz')
            assert m['sha']==h==sha(f.read_bytes())
            assert m['classes']==meta['classes'] and m['modes'][:5]==meta['modes'][:5]
            sl=slice(2*m['start']+dev,2*m['stop']+dev,2)
            with np.load(f) as a:
                for k in ('sketches','class_ids'):np.testing.assert_array_equal(a[k],z[k][sl])
                for k in fields:np.testing.assert_array_equal(a[k][:,:5],z[k][sl,:5])
                np.testing.assert_array_equal(a['pair_changes'][:,:4],z['pair_changes'][sl,:4])
                none[sl]=one(m,a,'A11')
            assert not seen[sl].any()
            seen[sl]=True
    assert seen.all()
    mean,dev,both=[one(meta,z,k) for k in ('OnlyMean','ZeroMean','FP')]
    def stats(v):
        a=v.copy();a[:,-1]/=R*(17100-R)
        return {k:bs.ci(bs.total(x)) for k,x in zip(fields+['pair_vs_clip_pp'],a.T)}
    m0=mean-none;d0=dev-none;md=both-mean-dev+none
    np.testing.assert_allclose(m0+d0+md,both-none)
    return {k:stats(v) for k,v in dict(A11=none,OnlyMean=mean,ZeroMean=dev,FP=both,mean_alone=m0,dev_alone=d0,mean_given_dev=both-dev,dev_given_mean=both-mean,interaction=md,mean_avg=m0+md/2,dev_avg=d0+md/2,total=both-none).items()}

if __name__=='__main__':
    out=components(*load());write('interaction.json',out)
    for k,row in out.items():print(k,[round(x['mean'],4) for x in row.values()])
