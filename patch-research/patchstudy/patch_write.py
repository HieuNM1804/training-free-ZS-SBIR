"""Controlled intervention on the writes to patch tokens at block 11, evaluation only."""
from pathlib import Path
import hashlib,time
import patch_onset as experiment
from direct_core import features,labels,t,np,verified
from fp_reflect_encode import paths,Images,data
from shared_rival_limit import reference
from stable_terms import partition
from pair_language import shots,grade,earlier,record,main

STAGES=['att11','shared','deranged','local','write_only','11']


def derangement():
    rng=np.random.default_rng(42)
    p=np.arange(49)
    while np.any(p==np.arange(49)):
        p=rng.permutation(49)
    return p.tolist()


PERM=derangement()


def probe(m,rgb):
    x=m.begin(rgb)
    for block in m.L[:10]:
        x=block(x)
    b=m.L[10]
    u=x+b.attention(b.ln_1(x))
    d=b.mlp(b.ln_2(u))
    # The CLS row is never read by the frozen individual V projection.
    avg=d[1:].mean(0,keepdim=True)
    perm=d[[0]+[1+k for k in PERM]]
    def read(x):
        return m.message(m.read(x)[1])
    return t.stack([read(z) for z in (u,u+avg,u+perm,u+(d-avg),d,u+d)],1)


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'patch_onset')
    T=T.double()
    s=reference(f,Q,None,h,B,T)
    ck=shots(j,m,reference,s,T)
    _,L,Y,pi=labels(j)
    rows,ranks,full,maps,_,_=grade(j,s)
    for k in full:assert abs(np.subtract(full[k],old['metrics'][k])).max()<1.e-6
    _,files,gl,qs,_=paths('sketchy_'+j)
    ck['patch']=experiment.checks(m,qs,files,h)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==old['partition']
    lab=gl.cuda()
    gallery=[(h[g],lab[g]) for g in folds]
    audit=[[],[]]
    cubes=[[],[]]
    digest=hashlib.sha256()
    err=t.zeros((),device=h.device)
    n=0
    for raw in data.threaded_batches(Images(qs),96,10,True):
        digest.update(raw.numpy())
        z=probe(m,raw.cuda(non_blocking=True))
        e=n+len(raw)
        err=t.maximum(err,(z[:,-1]-V[n:e,1:].cuda(non_blocking=True)).abs().amax())
        for i,(H,labels_i) in enumerate(gallery):
            out=experiment.stats(j,z,H,labels_i,Y[n:e],audit[i] if n%1920==0 else None)
            cubes[i].append(out)
        n=e
        if n%3840==0 or n==len(qs):print(j,n,round(time.monotonic()-start,2),float(err),flush=True)
    assert digest.hexdigest()==old['check']['rgb'] and n==len(qs) and float(err)<2.e-4
    ck.update(max_final=float(err),rgb=digest.hexdigest())
    arr=[t.cat(c).cpu().numpy() for c in cubes]
    assert all(np.isfinite(x).all() for x in arr)
    idx=np.random.default_rng(42).permutation(n)
    curves=[experiment.curve(arr[i],arr[1-i],idx) for i in range(2)]
    combined={k:.5*(curves[0][k]+curves[1][k]) for k in curves[0]}
    y=Y.cpu().numpy()
    fp=maps['fp'][:,0]<50
    p=maps['p376'][:,0]<50
    result={k:experiment.report(combined,y,mask) for k,mask in [('all',y>=0),('both_under50',fp&p),
                  ('only_fp_under50',fp&~p),('only_p376_under50',~fp&p)]}
    print(j,[(k,round(v['at_depth'][0],3),round(v['transfer'][0],3),np.round(v['vs_last'],2).tolist())
          for k,v in result['all']['depth'].items()],flush=True)
    # Check endpoint choices against the complete KD replay from the depth study.
    cache='onset_diagnostics_'+j+'.npy'
    sha[cache]=verified((cache,'patch_onset'))
    assert sha[cache]==old['cache_digest']
    prev=np.load(cache,mmap_mode='r')
    for k,col in [('att11',-2),('11',-1)]:
        v=result['all']['depth'][k]
        before=old['diagnostic_only']['all']['depth'][k]
        changed=[int((a[:,STAGES.index(k),:,0].argmax(1)!=b[:,col,:,0].argmax(1)).sum())
                 for a,b in zip(arr,prev)]
        diff=abs(np.subtract(v['transfer'],before['transfer']))
        print(j,k,changed,diff,flush=True)
        assert diff[0]<.005 and diff[1]<.005 and max(changed)<10
        ck[k]=dict(changed=changed,delta=diff.tolist())
    samples=[experiment.validate(j,audit[i],lab[g]) for i,g in enumerate(folds)]
    record('patch_write',j,sha,ck,full,rows,ranks,L,Y,start,diagnostic_only=result,partition=info,
           fold_kd=samples,permutation=PERM,loader_workers=10,bootstrap_by_class=10000)


if __name__=='__main__':
    # Reuse exactly the same position audit and reporting code in this process.
    experiment.STAGES=STAGES
    experiment.probe=probe
    main(run)
