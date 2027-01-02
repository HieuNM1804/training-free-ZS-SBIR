"""Grade actual fp16 photo codes and same-budget controls on every pair."""
from dual_lookup_check import full_index
from dual_lookup import join,probabilities,gather,decode
from direct_core import features,post,labels,init,save,t,np,verified,interval
from ranking_depth import measure,metrics
from template_retention import report
import multiprocessing as mp
import time


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


@t.inference_mode()
def run(j):
    global ranks,ys,ls,rows,split
    F,H,Q,B,T,V,hashes=features(j)
    file='fill_choice'+j+'.npz'
    hashes[file]=verified((file,'fill_choice_encode'))
    with np.load(file) as obj:
        aug=t.tensor(obj['views'][:,1],device=T.device)
        aug=t.where(t.tensor(obj['same'],device=T.device)[:,None],Q,aug)
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    rows={}
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in
           ('p376','test','equal','equal_norm','two_test','two_p376')}
    def grade(key,s,sl):
        a,r=measure(s[:,pi],L,Y[sl],key in ranks)
        rows.setdefault(key,[]).append(a)
        if r is not None:ranks[key][sl]=r
    t64=T.double()
    direct=post(B.double(),t64)
    precise=full_index(B,t64,half=False)
    idx=full_index(B,T)
    wide=full_index(B,T,k=273)[2:]
    pr=probabilities(idx.image,T)
    half=pr.half()
    ri=t.tensor(np.random.default_rng(42).permutation(len(T))[:16],device=T.device)
    errors=[]
    # Limit temporary gather size for the larger one-sided controls.
    for k in (32,256,273):
        code=tuple(x[:,:k].contiguous() for x in wide)
        tag='equal' if k==273 else 'top'+str(k)
        for i in range(0,len(Q),96):
            sl=slice(i,i+96)
            q=probabilities(Q[sl],T)
            s=gather(q,code)
            grade(tag,s,sl)
            grade(tag+'_norm',s/code[1].float().sum(1),sl)
        print(j,tag)
    for i in range(0,len(Q),128):
        sl=slice(i,i+128)
        u=post(Q[sl].double(),t64)
        q=probabilities(Q[sl],T)
        m=join(q,idx,T,terms=True)
        d=join(u,precise,t64)
        base=u@direct.T
        errors.append((m['test'].double()-d).abs().amax())
        for key,val in m.items():grade(key,val,sl)
        other=dict(fp=F[sl]@H.T,p376=base,precise=d,random=join(q,idx,T,ri),
                   full16=q.half()@half.T,recompute=q@pr.T,
                   photo_norm=m['photo']/idx.p.float().sum(1))
        for key,val in other.items():grade(key,val,sl)
        del other,d,m
        two=(u+post(aug[sl].double(),t64))*.5
        two32=(q+probabilities(aug[sl],T))*.5
        grade('two_p376',two@direct.T,sl)
        grade('two_test',join(two32,idx,T),sl)
        grade('two_equal',gather(two32,wide),sl)
        if i%4096==0:print(j,i)
    z=report(j,names,rows,L,Y,dict(precision_delta=float(t.stack(errors).max())),hashes)
    rows={k:t.cat(v) for k,v in rows.items()}
    y=ys.numpy()
    z['two']={k:interval((rows['two_test']-rows[k])[:,int(j)-1].numpy(),y)
              for k in ['two_p376','two_equal','p376']}
    print('scored',j,{k:round(v[0],3) for k,v in z['metrics'].items()})
    del pr,half,direct
    with mp.get_context('fork').Pool(processes=len(ranks)) as pool:
        z['kd']=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    z['workers']=6
    save('dual_lookup_grade',j,z)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
