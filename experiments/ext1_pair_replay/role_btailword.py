"""Frozen Ext-1 diagnostic. Remove one coordinate per rank, labels only at AP."""
import os
from pathlib import Path
from .role_b1inverse import t,np,io,source,pv,nt

def omit(P,G,I):
    x=P@G.T;yield x
    for j,idx in enumerate(I.T):
        if j<2:
            yield P.scatter(1,idx[:,None],0.)@G.T
        else:
            yield x-P.gather(1,idx[:,None])*G.T[idx]

def ap(score,g,y):
    hit=(g[score.argsort(dim=1,descending=True,stable=True)]==y[:,None]).double()
    rank=t.arange(1,len(g)+1,dtype=hit.dtype,device=g.device)
    return (hit*hit.cumsum(1)/rank).sum(1)/hit.sum(1)

def assessed(score,g,y,err):
    # Conditional AP bounds for any alternate dot product within err of score.
    hit=(g[None,:]==y[:,None]).double()
    delta=err*(2*hit-1)
    return t.stack([ap(u,g,y) for u in (score,score-delta,score+delta)],1)

def radius(P,G):
    # Standard fp64 forward error, conservative for a dot and one subtraction.
    return (8*(P.size(1)+2)*t.finfo(t.double).eps)*P.abs().sum(1,True)*G.abs().amax()

def complement(G):
    peak=G.argmax(1)
    rest=G.scatter(1,peak[:,None],0.).sum(1)
    assert (G>=0).all() and (rest>0).all()
    return peak,rest,G.sum(1)

def peakless(P,G,peak):
    # Compute both terms outside the photo maximum without subtracting near-equals.
    return t.cat([P@v.scatter(1,i[:,None],0.).T for v,i in
                  zip(G.split(512),peak.split(512))],1)

def paired(P,G,idx,g,y,err,cache):
    main=[];control=[]
    if cache is not None:
        peak,rest,total=cache
        outside=peakless(P,G,peak)
    for j,x in enumerate(omit(P,G,idx)):
        if cache is not None and j:
            u=idx[:,j-1];match=u[:,None]==peak
            x=t.where(match,outside,x)
        main.append(assessed(x,g,y,err))
        if cache is None:continue
        if not j:
            control.append(main[-1]);continue
        den=t.where(match,rest,total-G.T[u])
        z=x/den
        bound=t.where(match,err,err/den)+z.abs()*(8*(G.size(1)+2)*t.finfo(G.dtype).eps)
        control.append(assessed(z,g,y,bound))
    return t.stack(main,1),t.stack(control,1) if control else None

@t.inference_mode()
def run(k):
    io.setup();t.set_num_threads(2);r,c=nt.cached()
    if k=='B':
        m=pv.rebuild(*c['W']);L=source(m,c['q'].cuda());G=c['g'].cuda().double()@m.output_atoms.T
    else:
        X,T=c['N'].cuda();L=100*(c['q'].cuda()@X.T)
        G=t.cat([(100*(x.cuda()@T.T)).softmax(1) for x in c['g'].split(512)]).double()
    assert (len(L),len(G),G.size(1))==(14179,17100,601 if k=='B' else 32875)
    g=t.from_numpy(r['g']).cuda();y=g[r['s']];rows=[]
    maxG=G.abs().amax();cache=None if k=='B' else complement(G);controls=[]
    for i in range(0,len(L),128):
        h=slice(i,i+128);b=L[h];idx=b.argsort(dim=1,descending=True,stable=True)[:,:33]
        P=b.softmax(1).double();prob=P.gather(1,idx)
        assert (prob[:,1:]<=prob[:,:-1]).all()
        err=radius(P,maxG)
        scores,V=paired(P,G,idx,g,y[h],err,cache)
        if V is not None:
            assert t.isfinite(V).all() and (V[:,:,1]<=V[:,:,0]).all() and (V[:,:,0]<=V[:,:,2]).all()
            controls.append(V.cpu())
        rows.append((scores.cpu(),idx.cpu(),prob.cpu(),b.gather(1,idx).cpu()))
        if i%4096==0:print(k,i,flush=True)
    A,I,U,V=[t.cat(x).numpy() for x in zip(*rows)];assert np.isfinite(A).all()
    assert (A[:,:,1]<=A[:,:,0]).all() and (A[:,:,0]<=A[:,:,2]).all()
    print(k,A[:,0,0].mean(),np.abs(A[:,0,0]-r[k][:,0]).mean(),flush=True)
    name='role_'+k.lower()+'tailword'
    np.savez_compressed(io.OUT/(name+'.npz'),conditional=t.cat(controls).numpy() if controls else np.empty(0),ap=A[:,:,0],bounds=A[:,:,1:],idx=I,prob=U,logit=V,ck=r['ck'],
        dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),caller=io.sha(Path(__file__).with_name(name+'.py')))
if __name__=='__main__':run('B')
