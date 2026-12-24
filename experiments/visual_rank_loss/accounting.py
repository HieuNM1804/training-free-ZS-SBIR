"""All changes at the original positive ranks, while accounting exactly for final AP."""
from report import *
from path_pairs import BASES

def analyze(meta,z,b):
    raw=z['path_data'];ap=z['ap_all'].astype(float);stats=lambda u:b.ci(b.total(u))
    np.testing.assert_allclose(raw[:,:,:,14]+ap[:,None,:],1,atol=1e-6,rtol=0)
    results={};dec={};by_class={}
    for h,k in enumerate(BASES):
        t=raw[:,h];a=MODES[k];w=t[:,k,0];den=b.total(w)
        def ratio(x):return b.ci(b.total(x),den)
        np.testing.assert_allclose(t[:,:,9]-t[:,:,10]+t[:,:,11],ap-ap[:,k,None],atol=1e-6,rtol=0)
        np.testing.assert_allclose(w,1-ap[:,k],atol=1e-6,rtol=0)
        for i,name in enumerate(MODES):
            key=name+'-'+a
            d=t[:,i];pair=[i,k];reverse=[k,i]
            for ij,fields in ((pair,[12,13]),(reverse,[13,12])):
                if ij in meta['pairs']:
                    np.testing.assert_array_equal(d[:,fields],z['pair_changes'][:,meta['pairs'].index(ij),:2])
            block=results[key]=dict(loss=stats(100*w),fixed=d[:,12].sum(),broken=d[:,13].sum(),ap_delta=stats((ap[:,i]-ap[:,k])*100),
                   recovered=stats(100*d[:,9]),new_errors=stats(100*d[:,10]),reweighted_shared=stats(100*d[:,11]),sd_ratio=stats(d[:,15]/t[:,k,15]))
            for prefix,j in [('raw',1),('standard',5)]:
                bad_pos=d[:,j];bad_neg=d[:,j+1];all_pos=d[:,j+2];all_neg=d[:,j+3]
                penalty_pos=all_pos-bad_pos;penalty_neg=bad_neg-all_neg
                shortfall=penalty_pos+penalty_neg;difference=penalty_neg-penalty_pos
                quantities=dict(error_margin=bad_pos-bad_neg,all_margin=all_pos-all_neg,hard_positive=penalty_pos,hard_negative=penalty_neg,shortfall=shortfall,negative_excess=difference)
                block[prefix]={s:ratio(u) for s,u in quantities.items()}
                if i==13 and k==1:
                    by_class[prefix]={s:b.total(u)/den for s,u in quantities.items()}
                    dec[prefix]=all(block[prefix][s]['ci95'][0]>0 for s in ['shortfall','hard_negative','negative_excess'])
                    # Separately count the cross term of simultaneous feature changes, raw cosine only.
            if i==13:
                cross=d-t[:,5]-t[:,10]+t[:,1]
                block['cross_raw']=dict(positive=ratio(cross[:,1]),negative=ratio(cross[:,2]),margin=ratio(cross[:,1]-cross[:,2]),ordinary=ratio(cross[:,3]-cross[:,4]))
    write('loss_account.json',results)
    write('decision.json',dict(passes=all(dec.values()),gates=dec,classes=meta['classes'],values=by_class))
if __name__=='__main__':
    meta,z=load();analyze(meta,z,Bootstrap(z['class_ids']))
