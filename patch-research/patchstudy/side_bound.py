"""Diagnostic use of labels after fixed rankings only. This is not an inference method."""
from reciprocal_core import scores,load_bank,t,np,time
from direct_core import labels,save,init,interval
from direct_ablation import earlier
from ranking_depth import measure


@t.inference_mode()
def run(j):
    start=time.monotonic()
    q,g,sha,_=load_bank(j)
    prev=earlier(j,sha,'reciprocal_grade')
    assert all(sha[k]==v for k,v in prev['inputs'].items())
    s,err=scores(q,g)
    del q,g
    _,L,Y,pi=labels(j)
    y=Y.cpu().numpy()
    c=int(j)-1
    rows={}
    checks={}
    for k,v in s.items():
        r=t.cat([measure(a[:,pi],L,b,False)[0] for a,b in zip(v.split(384),Y.split(384))]).cpu().numpy()
        checks[k]=float(abs(r[:,[c,c+2,4,5,11]].mean(0)-prev['metrics'][k]).max())
        assert checks[k]<1.e-7,(k,checks[k])
        rows[k]=r
    del s
    keys=['fp','reciprocal','photo']
    hit=np.stack([rows[k][:,11] for k in keys],1)
    nos=hit==0
    bad,rs,rp=nos.T
    trans=dict(no_hit=nos.sum(0).tolist(),none=int(nos.all(1).sum()),
               rescued_sketch_only=int((bad&~rs&rp).sum()),rescued_photo_only=int((bad&rs&~rp).sum()),
               rescued_both=int((bad&~rs&~rp).sum()),lost_both=int((~bad&rs&rp).sum()))
    for i,k in enumerate(keys[1:],1):
        tr=hit[:,i]-hit[:,0]
        trans[k]=dict(rescued=int((bad&~nos[:,i]).sum()),lost=int((~bad&nos[:,i]).sum()),
             delta_hits=interval(tr,y),gain=interval(tr.clip(min=0),y),loss=interval(tr.clip(max=0),y),
             delta_hits_on_fp_nonempty=float(tr[~bad].mean()),delta_hits_on_fp_empty=float(tr[bad].mean()))
    study={}
    for a,tag in enumerate(['all','200']):
        ap=np.stack([rows[k][:,a] for k in keys],1)
        base=ap[:,0]
        gain=ap-base[:,None]
        single=interval(gain[:,:2].max(1),y)
        if a==c:assert abs(single[0]-prev['oracle_delta_fp_or_reciprocal_only'][0])<1e-7
        study[tag]=dict(means=ap.mean(0).tolist(),sketch_delta=interval(gain[:,1],y),
            photo_delta=interval(gain[:,2],y),ceiling=float(ap.max(1).mean()),
            delta_ceiling=interval(gain.max(1),y),fp_or_sketch_only=single,
            extra_from_photo=interval(gain.max(1)-gain[:,:2].max(1),y),
            strict_wins=[int((ap[:,i]>np.delete(ap,i,1).max(1)).sum()) for i in range(3)])
    print(j,trans,study,flush=True)
    save('side_bound',j,dict(keys=keys,queries=len(y),seed=42,bootstrap_by_class=10000,inputs=sha,checks=checks,
        fp_error=err,transitions=trans,diagnostic_only=study,seconds=time.monotonic()-start,
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
