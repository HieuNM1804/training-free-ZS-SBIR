"""P114. Analysis of locked triplets after retrieval and KD scoring."""
from report import *
from path_pairs import SOURCE_FIELDS

def analyze(meta,z,b):
    raw=z['path_data'];src=raw[:,:,0,:];sel=raw[:,:,1:,:]
    ap=z['ap_all'].astype(float)*100
    np.testing.assert_allclose(src[:,:,8]+src[:,:,1]/(src[:,:,0]*src[:,:,12]),ap/100,atol=1e-6,rtol=0)
    assert (src[:,:,12]==src[:,0:1,12]).all() and (src[:,:,12]>1).all()
    assert (sel[:,:,:,2:5].sum(3)==sel[:,:1,:,0]).all()
    assert not sel[:,[1,4],:,2:4].any()
    assert not sel[:,3,:4,3:5].any() and not sel[:,3,4:,2:4].any()
    ci=lambda d:b.ci(b.total(d))
    per_mode={}
    for j,k in enumerate(MODES):
        row=per_mode[k]={}
        for h,field in enumerate(SOURCE_FIELDS):
            x=src[:,j,h];r=ci(x)
            row[field]=dict(mean=r['mean'],delta_FP=ci(x-src[:,1,h]))
        row['source_AP_points']=ci(100*src[:,j,1]/src[:,j,0]/src[:,j,12])
    write('source.json',per_mode)
    factorial={}
    for domain,off,context,direct in [('photo',5,6,7),('sketch',10,11,12),('both',13,14,15)]:
        stats=factorial[domain]={}
        for name,y in [('AP',ap),('AP200',z['ap200'].astype(float)*100),('source_win_pct',100*src[:,:,2]),('source_margin',src[:,:,3]),('class_margin',src[:,:,4])]:
            a,w,c,d=y[:,1],y[:,off],y[:,context],y[:,direct]
            stats[name]=dict(write=ci(a-c),write_alone=ci(d-w),context=ci(a-d),context_alone=ci(c-w),interaction=ci(a-c-d+w))
    write('factorial.json',factorial)
    # Identical class and FP rank/margin cells. Standardize both groups to the exposed population.
    counts=b.total(sel[:,0,:,0]);n0,n1=counts[:,:4],counts[:,4:]
    good=(n0>0)&(n1>0);w=np.where(good,n0,0);den=w.sum(1)
    assert np.all(den>0)
    matched=dict(eligible=counts,used=w,coverage=w.sum()/n0.sum(),unique_positive_source=sel[:,0,:4,7].sum())
    for name,idx,scale in [('margin',1,1),('wins',2,100)]:
        table=matched[name]={};vectors={}
        for j,k in enumerate(MODES):
            sums=b.total(sel[:,j,:,idx])*scale
            a=(sums[:,:4]*good).sum(1);g=(w*sums[:,4:]/np.maximum(n1,1)).sum(1)
            vectors[j]=(a,g);table[k]=dict(target=b.ci(a,den),reference=b.ci(g,den))
        for j in (1,5,7,8,9):
            x,y=vectors[6];a,g=vectors[j]
            table['P01-'+MODES[j]]=dict(target=b.ci(x-a,den),reference=b.ci(y-g,den),interaction=b.ci(x-a-y+g,den))
    write('matched.json',matched)
    result={}
    for lab,j in [('FP',1),('Qproj',2),('P00',5),('Psham',8),('Pangle',9),('Q01',11)]:
        result['P01-'+lab]=ci(ap[:,6]-ap[:,j])
    result['eligible']=bool(min(r['ci95'][0] for r in result.values())>0 and result['P01-Qproj']['mean']>=2 and all(matched[k][j]['interaction']['ci95'][0]>0 for k in ['wins','margin'] for j in ['P01-P00','P01-Psham']))
    write('decision.json',result)
if __name__=='__main__':
    meta,z=load();analyze(meta,z,Bootstrap(z['class_ids']))
