"""Audit the cost of rescuing a triplet. All ranks are from KD after scoring."""
from report import *

def costs(meta,z,b):
    book=z['path_data'].sum(1)
    out={}; base=book[:,0,0]; common=book[:,0,4]; persistent=book[:,0,6]
    assert np.all(base>=common) and np.all(common>=persistent)
    for i,name in enumerate(MODES):
        if i==1:continue
        key=[i,1] if i else [1,0]
        k=meta['pairs'].index(key)
        good,bad=z['pair_changes'][:,k,:2].T
        if not i:good,bad=bad,good
        rescued=book[:,1+i,6];deep=book[:,17+i,6]
        assert (good>=rescued).all() and (rescued>=deep).all() and (deep>=0).all()
        assert (base-good<=base-rescued).all() and (good-rescued<=base-common).all()
        more_errors=base-good+bad
        assert np.all(more_errors>=common-rescued)
        stats=lambda x:b.ci(b.total(x))
        out[name]=dict(original=base.sum(),joint=common.sum(),deep=persistent.sum(),all_fixed=good.sum(),all_harmed=bad.sum(),final_wrong=more_errors.sum(),
                       persistent_fixed=deep.sum(),other_shared_fixed=(rescued-deep).sum(),outside_shared_fixed=(good-rescued).sum(),
                       net_pairs_per_query=stats(good.astype(float)-bad),
                       net_ap=stats(100*(z['ap_all'][:,i].astype(float)-z['ap_all'][:,1])),
                       joint_removed_loss_at_FP_ranks=stats(100*book[:,1+i,7]),
                       persistent_removed_loss_at_FP_ranks=stats(100*book[:,17+i,7]))
    assert out['CLIP']['final_wrong']>=33374901437
    write('costs.json',out)
if __name__=='__main__':
    meta,z=load();costs(meta,z,Bootstrap(z['class_ids']))
