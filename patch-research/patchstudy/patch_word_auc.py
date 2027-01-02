"""How much patch oracle utility survives a substitution of words for photos? Labels only for evaluation."""
from patch_objective import reference,score_selections,shots,grade,record,evaluate,main
from stable_terms import *
from direct_ablation import deltas


def text_oracles(x,T,targets):
    valid=targets>=0
    ids=targets.clamp_min(0)
    perm=t.as_tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    assert not (perm[ids[valid]]==ids[valid]).any()
    center=T.mean(0)
    rows=[]
    ties=[]
    err=[]
    for i in range(0,len(x),64):
        sl=slice(i,i+64)
        a=x[sl].double()
        z=a@T.T
        index=ids[sl]
        by_id=lambda v:z.gather(2,v[:,None,None].expand(-1,50,1))
        truth=by_id(index)
        fake=by_id(perm[index])
        # Double the count to retain half credit for ties. A smaller rank gives a larger AUC.
        def rank(b):
            return (z>b).sum(2)*2+((z==b).sum(2)-1)
        r=rank(truth)
        s=rank(fake)
        raw=truth.squeeze(2)
        centered=(a@(T[index]-center)[:,:,None]).squeeze(2)
        win=r==r.amin(1,True)
        choice=t.stack([r.argmin(1),centered.argmax(1),raw.argmax(1),
                        s.argmin(1),centered.masked_fill(~win,-t.inf).argmax(1)],1)
        choice[~valid[sl]]=0
        rows.append(choice)
        ties.append(win.sum(1))
        if i==0:
            diff=abs(raw-a@center-centered).max()
            assert diff<1.e-10
            above=z[:2].sort(dim=2,descending=True,stable=True).values
            ref=(above>truth[:2]).sum(2)*2+(above==truth[:2]).sum(2)-1
            assert t.equal(ref,r[:2])
            err.append(float(diff))
    return dict(zip(['word_auc','center','raw','permutation','break_ties'],t.cat(rows).unbind(1))),t.cat(ties),err


def report(sets,y,mask,ties):
    a={k:((sets[0][k]+sets[1][k])*.5)[mask] for k in sets[0]}
    lab=y[mask]
    ci=lambda x:interval(x,lab)
    return dict(n=len(lab),classes=len(np.unique(lab)),multiple_best=ci(100.*(ties[mask]>1)),
        metrics={k:v.mean(0).tolist() for k,v in a.items()},
        vs_fp={k:deltas(v-a['fp'],lab) for k,v in a.items() if k!='fp'},
        word_minus={k:ci(a['word_auc'][:,0]-v[:,0]) for k,v in a.items() if k!='word_auc'})


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prev=earlier(j,sha,'write_covariance')
    split=earlier(j,sha,'tail_specificity')
    T=T.double()
    s=reference(f,Q,None,h,B,T)
    check=shots(j,m,reference,s,T)
    # All 49 patch score lines are independent of the set of candidates.
    x=V.cuda()
    def patch_score(u,a,v,b,c,d):
        r=t.cat([u[:,None],v],1)@b.T
        return {str(k):v for k,v in enumerate(r.unbind(1))}
    ids=np.linspace(0,len(x)-1,8,dtype=int).tolist()
    sample=x[ids]@h.T
    # Use flat indexing for the selected rows while avoiding a full Qx49xG buffer.
    class Ref:
        def __init__(self,k):self.k=k
        def __getitem__(self,index):
            assert index==ids
            return sample[:,self.k]
    pixel=shots(j,m,patch_score,{str(k):Ref(k) for k in range(50)},T)
    check['patch_max_abs']=max(pixel['max_abs'].values())
    names,L,Y,pi=labels(j)
    rows,ranks,metrics,maps,_,_=grade(j,s)
    for k in metrics:assert abs(np.subtract(metrics[k],prev['metrics'][k])).max()<1.e-6
    _,files,gl,qs,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==split['partition']
    lab=gl.cuda()
    ids,sha['evaluation_names']=tags(names,T.device)
    named=ids[Y]>=0
    choices,ties,ck=text_oracles(x,T,ids[Y])
    check['centering_error']=max(ck)
    sets=[]
    checks=[]
    for i,sub in enumerate(folds):
        vals,vc=evaluate(j,x,h[sub],lab[sub],Y)
        pick=dict(fp=t.zeros_like(Y),p376=None,**choices,photo_auc=vals[:,:,0].argmax(1))
        other=folds[1-i]
        scores,kd=score_selections(j,x,pick,h[other],lab[other],Y,s['p376'][:,other])
        sets.append(scores)
        checks.append(dict(explicit=vc,kd=kd))
        print(j,i,'held',[(k,round(float(v[:,0].mean()),3)) for k,v in scores.items()],flush=True)
    cl=Y.cpu().numpy()
    hard=(maps['fp'][:,0]<50)&(maps['p376'][:,0]<50)
    a=maps['fp'][:,2]>0
    b=maps['p376'][:,2]>0
    masks=dict(all=cl>=0,mapped=named.cpu().numpy(),both_under50=hard,fp_only=~a&b,p376_only=a&~b,both_miss=a&b)
    result={k:report(sets,cl,v,ties.cpu().numpy()) for k,v in masks.items()}
    old=earlier(j,sha,'patch_objective' if j=='1' else 'patch_objective_replay')
    for group in ('all','mapped','both_under50'):
        for k,r in [('photo_auc','all_auc'),('fp','fp'),('p376','p376'),('center','name')]:
            v=old['diagnostic_only'][group]['metrics'][r]
            assert abs(np.subtract(v,result[group]['metrics'][k])).max()<1.e-6,(group,k)
    print(j,'mapped',result['mapped']['word_minus'],flush=True)
    record('patch_word_auc',j,sha,check,metrics,rows,ranks,L,Y,start,diagnostic_only=result,
           partition=info,fold_kd=checks,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
