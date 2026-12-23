"""Separate the two leading sketch coordinates from the remaining evidence."""
from pathlib import Path
import os
from .role_b1inverse import io,t,np,nt,pv,source,normalize,metric


def partition(P,idx,order):
    H=t.zeros_like(P).scatter_(1,idx,P.gather(1,idx))
    D=P-H
    # Restrict one global random ordering to each row's complementary IDs.
    keep=t.ones_like(P,dtype=t.bool).scatter_(1,idx,False)
    perm=order.expand_as(P)
    Z=H.clone()
    Z[keep]=P.gather(1,perm)[keep[:,order]]
    assert t.equal(Z.gather(1,idx),P.gather(1,idx))
    return H,D,Z


@t.inference_mode()
def run(key):
    io.setup();t.set_num_threads(2);ref,c=nt.cached();B=key=='B'
    q,g=[c[z].cuda() for z in 'qg'];m=pv.rebuild(*c['W']) if B else None
    if B:
        L=source(m,q);G=g;F=pv.query(m,q,601,30.)
    else:
        X,T=c['N'].cuda();L=100*(q@X.T);G=(100*(g@T.T)).softmax(1);F=L.softmax(1)
    P=L.softmax(1) if B else F
    idx=L.topk(2,1).indices
    order=t.from_numpy(np.random.default_rng(42).permutation(P.size(1))).long().cuda()
    def read(a):
        x=a/a.sum(1,keepdim=True)
        return normalize(x@m.output_atoms,dim=1).float() if B else x
    lab=t.from_numpy(ref['g']);y=lab[ref['s']];scores=[];checks=[]
    assert (len(q),len(g),P.size(1))==(14179,17100,601 if B else 32875)
    for start in range(0,len(y),64):
        sl=slice(start,start+64);a=P[sl];H,D,Z=partition(a,idx[sl],order)
        assert t.equal(a,H+D) and (D.sum(1)>0).all()
        assert t.equal(a.sort(1).values,Z.sort(1).values)
        h,d0=H.sum(1,True),D.sum(1,True)
        restored=(H/h)*h+(D/d0)*d0
        checks.append(t.stack([(restored-a).abs().max(),(read(restored)-F[sl]).abs().max()]))
        out=[]
        for f in (F[sl],read(H),read(D),read(Z)):
            s=(f@G.T).cpu()
            out.append(metric.evaluate.batched_metrics(s,y[sl],lab,0,100))
        scores.append(t.stack(out,1))
    data=t.cat(scores).numpy();err=t.stack(checks).amax(0).cpu().numpy()
    diff=abs(data[:,0]-ref[key][:,:2]);print('max check',err,'baseline',diff.max(0),diff.mean(0))
    assert np.isfinite(data).all() and err.max()<2e-5 and diff.mean(0).max()<1e-6
    print(key,'F H R P',data.astype(float).mean(0),flush=True)
    name='role_'+key.lower()+'posttwo'
    np.savez_compressed(io.OUT/(name+'.npz'),data=data,check=err,idx=idx.cpu().numpy(),
        code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),
        dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=ref['ck'],
        caller=io.sha(Path(__file__).with_name(name+'.py')),pv=io.sha(pv.__file__),
        src=io.sha(Path(__file__).with_name('role_b1inverse.py')))

if __name__=='__main__':run('B')
