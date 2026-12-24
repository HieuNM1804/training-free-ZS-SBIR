from report import *

def contrast(x):
    d={}
    for i in (1,2,5,7,8,9,12,13,14,15):
        d['QM' if i==1 else 'QM_'+MODES[i]]=x[:,6]-x[:,i]
    d.update(QI_QT=x[:,8]-x[:,7],PM=x[:,9]-x[:,1],PM_PT=x[:,9]-x[:,10],
             Q_interaction=x[:,1]-x[:,6]-x[:,8]+x[:,7],
             P_interaction=x[:,1]-x[:,9]-x[:,11]+x[:,10])
    return d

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
    h1={k+'_'+t:stats[k][t]['ci95'][0]>0 for k in ['ap','pair_pp'] for t in ['QM','QM_QT']}
    h1.update({t:stats['ap'][t]['ci95'][0]>0 for t in ['QM_PM','QM_Sham','QM_Equal','QM_Angle']})
    local=read(D/'matched.json')['FP-with-Qproj']['fix']['strict_flip_pp']['QM-Sham']['target']
    h1['specific']=local['ci95'][0]>0
    h2={}
    for key,ref in [('QM','FP'),('QM_Qproj','Qproj')]:
        a=stats['ap'][key];t=read(D/'paired.json')['QM-'+ref]['transitions']
        for k,v in dict(gain=a['mean']>=2,ci=a['ci95'][0]>0,loo=a['loo'][0]>0,net=t['fixed']>t['broken'],hits=t['entered200']>t['left200']).items():h2[key+'_'+k]=v
    write('mediation.json',stats);write('gates.json',dict(h1=h1,h2=h2,pass_h1=all(h1.values()),pass_h2=all(h2.values())))
    print(h1,h2)
    return stats
