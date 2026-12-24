from report import *

def contrast(x):
    return dict(A_minus_D=x[:,8]-x[:,9],A_minus_sham=x[:,8]-x[:,5],QA=x[:,6]-x[:,1],
                QA_minus_Qproj=x[:,6]-x[:,2],Qproj=x[:,2]-x[:,1],QD=x[:,7]-x[:,1],
                Q_minus_P=x[:,2]-x[:,3],QA_minus_QD=x[:,6]-x[:,7],Qproj_minus_sham=x[:,2]-x[:,5],
                Qproj_minus_QD=x[:,2]-x[:,7],Qproj_minus_Solo=x[:,2]-x[:,10],QA_minus_Solo=x[:,6]-x[:,10],
                PA_minus_BothA=x[:,13]-x[:,15],Qproj_minus_AngleA=x[:,2]-x[:,8],Qproj_minus_AngleD=x[:,2]-x[:,9])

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
    h1={k+'_'+t:stats[k][t]['ci95'][0]>0 for k in ['ap','pair_pp'] for t in ['A_minus_D','A_minus_sham']}
    h2={}
    for key,ref in [('QA','FP'),('QA_minus_Qproj','Qproj')]:
        a=stats['ap'][key];t=read(D/'paired.json')['QA-'+ref]['transitions']
        for k,v in dict(gain=a['mean']>=2,ci=a['ci95'][0]>0,loo=a['loo'][0]>0,net=t['fixed']>t['broken'],hits=t['entered200']>t['left200']).items():h2[key+'_'+k]=v
    write('mediation.json',stats);write('gates.json',dict(h1=h1,h2=h2,pass_h1=all(h1.values()),pass_h2=all(h2.values())))
    print(h1,h2)
    return stats
