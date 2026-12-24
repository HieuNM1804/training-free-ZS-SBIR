from report import *

def contrast(x):
    base=x[:,3]-x[:,2]
    i,m,j=[x[:,a]-x[:,b]-base for a,b in ((5,4),(9,8),(11,10))]
    return dict(G_I=i,G_neg=m,G_J=j,spec_neg=i-m,spec_J=i-j,projection=x[:,6]-x[:,1],
                proj_vs_sham=x[:,6]-x[:,7],q_cls=x[:,12]-x[:,3],p_cls=x[:,13]-x[:,3],
                cls_cross=x[:,5]+x[:,3]-x[:,12]-x[:,13],q_proj=x[:,14]-x[:,1],p_proj=x[:,15]-x[:,1])

def mediation(z,bs):
    pos,neg,sd=z['path_data'][:,3,0,0].transpose(1,0,2)
    assert (sd>0).all()
    n=z['joint'].sum((1,2,3))
    t=z['pair_changes'][:,:15,:2].astype(float)
    rate=np.column_stack([np.zeros(len(n)),100*(t[:,:,0]-t[:,:,1])/n[:,None]])
    stats={}
    for k,x in dict(ap=z['ap_all'].astype(float)*100,ap200=z['ap200'].astype(float)*100,
                    pair_pp=rate,margin=pos-neg,std_margin=(pos-neg)/sd,hits=z['hits200'].astype(float)).items():
        stats[k]={a:bs.ci(bs.total(v)) for a,v in contrast(x).items()}
    h1={k+'_'+t:stats[k][t]['ci95'][0]>0 for k in ['ap','pair_pp'] for t in ['spec_neg','spec_J']}
    ap=stats['ap']['projection']
    tr=read(D/'paired.json')['Proj-FP']['transitions']
    fix=read(D/'matched.json')['FP-with-CLIP']['fix']['strict_flip_pp']['Proj-Sham']['other']
    h2=dict(gain=ap['mean']>=2,ci=ap['ci95'][0]>0,loo=ap['loo'][0]>0,more_repairs=tr['fixed']>tr['broken'],more_hits=tr['entered200']>tr['left200'],sham=stats['ap']['proj_vs_sham']['ci95'][0]>0,shared_errors=fix['ci95'][0]>0)
    write('mediation.json',stats);write('gates.json',dict(h1=h1,h2=h2,pass_h1=all(h1.values()),pass_h2=all(h2.values())))
    print(h1,h2)
    return stats
