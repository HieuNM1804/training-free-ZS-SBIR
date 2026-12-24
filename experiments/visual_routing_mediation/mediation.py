"""Signed contribution to the query change. Only the last two terms use symmetric order."""
from report import *

def split(x):
    m,b,c,f,h,g=[x[:,i]-x[:,j] for i,j in [(1,4),(9,8),(11,10),(13,12),(15,14),(3,2)]]
    terms=dict(attention_bias=b-m,cls=c-b,mlp=((f-c)+(g-h))/2,beta=((h-c)+(g-f))/2)
    np.testing.assert_allclose(sum(terms.values()),g-m,atol=1e-12)
    return dict(M=m,B=b,X=c,F=f,H=h,full=g,interaction=g-m,**terms,
        mlp_minus_bias=terms['mlp']-terms['attention_bias'],mlp_minus_cls=terms['mlp']-terms['cls'],
        mlp_minus_beta=terms['mlp']-terms['beta'],mlp_without_beta=f-c,mlp_with_beta=g-h,
        sketch=x[:,6]-x[:,4],photo=x[:,7]-x[:,4],both_minus_independent=m-(x[:,6]-x[:,4])-(x[:,7]-x[:,4]))

def mediation(z,bs):
    pos,neg,sd=z['path_data'][:,3,0,0].transpose(1,0,2)
    assert (sd>0).all()
    npairs=z['joint'].sum((1,2,3))
    delta=z['pair_changes'][:,:15,0]-z['pair_changes'][:,:15,1]
    rate=np.column_stack([np.zeros(len(npairs)),100*delta/npairs[:,None]])
    stats={}
    for name,x in dict(ap=100*z['ap_all'].astype(float),ap200=100*z['ap200'].astype(float),
                      hits=z['hits200'].astype(float),pair_pp=rate,margin=pos-neg,
                      std_margin=(pos-neg)/sd,positive=pos,negative=neg).items():
        stats[name]={k:bs.ci(bs.total(v)) for k,v in split(x).items()}
    screen={k:stats['ap'][k]['ci95'][0]>0 for k in ('mlp','mlp_minus_bias','mlp_minus_cls','mlp_minus_beta')}
    screen['std_margin']=stats['std_margin']['mlp']['ci95'][0]>0
    screen['pair_accuracy']=stats['pair_pp']['mlp']['ci95'][0]>0
    write('mediation.json',stats)
    write('gates.json',dict(screen=screen,passed=all(screen.values())))
    print('P109',screen)
    return stats
