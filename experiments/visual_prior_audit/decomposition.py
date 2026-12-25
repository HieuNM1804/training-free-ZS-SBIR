"""Paired contrasts. The encoder has no access to these observables."""
import numpy as np

def analyze(meta,z,bs):
    m=meta['modes'];h=z['path_data'];ap=100*z['ap_all'].astype(float)
    np.testing.assert_allclose(h[:,:2,0,0].sum(1),1-ap[:,0]/100,atol=2e-6)
    np.testing.assert_allclose(h[:,2:5].sum(1),h[:,0],atol=1e-9)
    np.testing.assert_allclose(h[:,6,:,0],h[:,:2,:,1].sum(1),atol=1e-9)
    assert not h[:,0,0,1:3].any()
    den=h[:,0,0,0];ci=lambda v,d=None:bs.ci(bs.total(v),None if d is None else bs.total(d))
    def effects(v,d=None):
        base,ar,drop,boost=v[:,[0,6,7,8]].T
        self_effect=(drop-base+ar-boost)/2
        patch=(boost-base+ar-drop)/2
        np.testing.assert_allclose(self_effect+patch,ar-base,atol=1e-9)
        return dict(patch=ci(patch,d),drop=ci(self_effect,d),difference=ci(boost-drop,d),
            interaction=ci(ar-boost-drop+base,d),QQ_QK=ci(v[:,13]-v[:,14],d),
            QQ_Identity=ci(v[:,13]-v[:,15],d),side_interaction=ci(ar+base-v[:,9]-v[:,10],d),
            sketch_difference=ci(v[:,20]-v[:,22],d),photo_difference=ci(v[:,21]-v[:,23],d))
    data=dict(ap=effects(ap),fix=effects(100*h[:,0,:,1],den),margin=effects(h[:,0,:,3],den),
              conditional_source=effects(100*h[:,7,:,2]),other_ap=effects(100*h[:,7,:,5]))
    obs={k:dict(source=ci(100*h[:,7,i,2]),repair=ci(100*h[:,0,i,1],den),
                tie=ci(100*h[:,0,i,2],den),deltaPsham=ci(ap[:,i]-ap[:,4]),
                deep=ci(100*h[:,4,i,1],h[:,4,i,0])) for i,k in enumerate(m)}
    ok=lambda k,g:data[k][g]['ci95'][0]>0
    gates=dict(H1=all(ok(k,'difference') for k in ('ap','fix','margin')),
               H2=all(ok(k,g) for k in ('ap','fix') for g in ('QQ_QK','QQ_Identity')))
    return dict(gates=gates,effects=data,observations=obs,scope='prior audit only')
