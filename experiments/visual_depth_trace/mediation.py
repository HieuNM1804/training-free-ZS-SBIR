from report import *

def mediation(z,bs):
    u=z['path_data'];ap=z['ap_all'].astype(float)*100
    ci=lambda d:bs.ci(bs.total(d))
    pct=lambda x,y:bs.ci(bs.total(100*x),bs.total(y))
    v=u.sum(1);a=v[:,0]
    np.testing.assert_allclose(ap[:,1]+100*a[:,1],100,rtol=0,atol=1e-4)
    assert np.all(a[:,4]<=a[:,2]) and np.all(a[:,6]<=a[:,4])
    b=read(D.parent/'P112/common.json')
    assert b['common_min']<=a[:,2].sum()<=b['common_max']
    masks=v[:,33:37].reshape(-1,16,2)
    np.testing.assert_allclose(masks.sum(1),a[:,4:6],atol=1e-8)
    np.testing.assert_allclose(masks[:,[7,15]].sum(1),a[:,6:8],atol=1e-8)
    md=dict(FP_loss=ci(a[:,1]*100),kd_common=a[:,2].sum(),kd_loss=ci(a[:,3]*100),strict_common=a[:,4].sum(),strict_loss=ci(a[:,5]*100),persistent_pct=pct(a[:,7],a[:,5]),persistent_loss=ci(100*a[:,7]),persistent_clip_loss=ci(100*masks[:,15,1]),mask_loss=[ci(100*masks[:,j,1]) for j in range(16)],by_rank=[])
    for j in range(3):
        t=u[:,j,0];md['by_rank'].append(dict(all=ci(t[:,1]*100),common=ci(t[:,5]*100),persistent=ci(t[:,7]*100)))
    for tag,base,off in [('common',5,1),('persistent',7,17)]:
        md[tag]={}
        for i,m in enumerate(MODES):
            t=v[:,off+i];md[tag][m]=dict(fixed=t[:,0].sum(),ties=t[:,2].sum(),removed_weight=ci(100*t[:,1]),fraction=pct(t[:,1],a[:,base]),margin=bs.ci(bs.total(t[:,5]),bs.total(a[:,base])))
    def contrasts(x):
        return dict(QK_QV=x[:,11]-x[:,12],PK_PV=x[:,13]-x[:,14],
            Qinteraction=x[:,1]+x[:,7]-x[:,11]-x[:,12],Pinteraction=x[:,1]+x[:,8]-x[:,13]-x[:,14],
            Q_attn=x[:,9]-x[:,7],P_attn=x[:,10]-x[:,8],Q_mlp=x[:,1]-x[:,9],P_mlp=x[:,1]-x[:,10],
            Q_total=x[:,1]-x[:,7],P_total=x[:,1]-x[:,8],joint_total=x[:,1]-x[:,4],
            coupling=x[:,1]+x[:,4]-x[:,7]-x[:,8],coupling_mlp=x[:,1]+x[:,5]-x[:,9]-x[:,10])
    cnt=z['pair_changes'][:,:15,:2].astype(float)
    net=np.column_stack((np.zeros(len(ap)),100*(cnt[:,:,0]-cnt[:,:,1])/z['joint'].sum((1,2,3))[:,None]))
    for k,t in [('ap',ap),('pair_pp',net),('hits',z['hits200'].astype(float))]:md[k]={key:ci(w) for key,w in contrasts(t).items()}
    gates=dict(persistent=md['persistent_pct']['ci95'][0]>50,QV=md['ap']['QK_QV']['ci95'][0]>0,PV=md['ap']['PK_PV']['ci95'][0]>0)
    write('mediation.json',md);write('gates.json',gates)
    print('H',gates,'loss',md['strict_loss'],md['persistent_pct']);return md
