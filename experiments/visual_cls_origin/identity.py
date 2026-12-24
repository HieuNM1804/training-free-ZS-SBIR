"""Post-scoring diagnostic only. No training, scoring or rankings computed here."""
from report import *

def identity(z,bs):
    p,n,s=z['path_data'][:,3,0,0].transpose(1,0,2)
    u=s[:,13]/s[:,15]
    ep=p[:,13]-u*p[:,15]; en=n[:,13]-u*n[:,15]
    ap=100*z['ap_all'].astype(float)
    diff=ap[:,13]-ap[:,15]
    measure=dict(u=u,lost_pos=p[:,1]-u*p[:,6],lost_neg=n[:,1]-u*n[:,6],
        lost_margin=(p[:,1]-n[:,1])-u*(p[:,6]-n[:,6]),
        rescaling=ap[:,15]-ap[:,6],ordering_gap=diff,
        qdyn_minus_pdyn=ap[:,2]-ap[:,3],qcommon_minus_pcommon=ap[:,6]-ap[:,13],
        asymmetric_excess=ap[:,2]-ap[:,3]-ap[:,6]+ap[:,13])
    out={k:bs.ci(bs.total(x)) for k,x in measure.items()}
    out.update(min_u=u.min(),max_u=u.max(),mean_errors=np.array([abs(ep).max(),abs(en).max()]),
            max_abs_AP_pp=abs(diff).max(),AP_changed=np.count_nonzero(diff),
            KD=read(D/'paired.json')['BothA-PA']['transitions'])
    out['within_tol']=np.max(out['mean_errors'])<=1e-5 and u.max()<=1+1e-5
    write('identity.json',out)
    return out

if __name__=='__main__':
    meta,z=load();r=identity(z,Bootstrap(z['class_ids']))
    for k,v in r.items():print(k,v if not isinstance(v,dict) or 'mean' not in v else [v['mean'],v['ci95']])
