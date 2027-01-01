"""Order versus mass in the exponential agreement score. No test query statistics."""
from word_geometry import load_words,mix,init,interval,measure,save,paths
import torch as t
import numpy as np


def codes(z,T,D,order):
    n=len(T)
    r=t.arange(1,n+1,dtype=t.float64,device=T.device)
    gauss=t.special.ndtri(1-(r-.5)/n)
    inv=(1/r)/(1/r).sum()
    for x in z.split(384):
        a=(90*x.double())@T.T
        b=(90*x.double())@D.T
        raw=a if order=='R' else b
        other=b if order=='R' else a
        u,ix=raw.sort(dim=1,descending=True,stable=True)
        v=other.sort(dim=1,descending=True,stable=True).values
        if order=='M':u,v=v,u
        yield {tag:t.empty_like(u).scatter_(1,ix,val) for tag,val in [
            ('R',u.softmax(1)),('M',v.softmax(1)),('G',(raw.std(1,keepdim=True,correction=0)*gauss).softmax(1)),
            ('I',inv[None].expand_as(u))]}


@t.inference_mode()
def score(j,Q,B,T,D):
    _,_,gl,_,labels=paths('sketchy_'+j)
    L,Y=gl.cuda(),labels.cuda()
    rows={}
    for order in ['R','M']:
        # Build one ranking at a time. At most four fp64 photo matrices on the GPU.
        bank={k:t.empty((len(B),len(T)),device=T.device,dtype=t.float64) for k in 'RMGI'}
        n=0
        for part in codes(B,T,D,order):
            stop=n+len(part['R'])
            for k,v in part.items():bank[k][n:stop]=v
            n=stop
        del part,v
        assert n==len(B)
        n=0
        for part in codes(Q,T,D,order):
            stop=n+len(part['R'])
            for kl in ('RR','RM','MR','MM','GG','II'):
                k,l=kl
                key=order+k+'_'+order+l
                s=part[k]@bank[l].T
                rows.setdefault(key,[]).append(measure(s,L,Y[n:stop],j).cpu())
            n=stop
        assert n==len(Y)
        n=0
        for opposite in codes(Q,T,D,'M' if order=='R' else 'R'):
            stop=n+len(opposite['R'])
            key=('M' if order=='R' else 'R')+'R_'+order+'R'
            s=opposite['R']@bank['R'].T
            rows.setdefault(key,[]).append(measure(s,L,Y[n:stop],j).cpu())
            n=stop
        del bank,part,opposite
        print('computed',j,order)
    return {k:t.cat(r).double().numpy() for k,r in rows.items()},labels.numpy()


def run(j):
    _,_,_,_,Q,B,U=load_words(j)
    T=U.double()-U.double().mean(0)
    D=mix(T,42)
    full,y=score(j,Q,B,T,D)
    assert all(np.isfinite(a).all() and len(a)==len(Q) for a in full.values())
    means={k:x.mean(0).tolist() for k,x in full.items()}
    assert abs(means['RR_RR'][0]-[76.4423,75.3222][int(j)-1])<.001
    assert abs(means['MM_MM'][0]-[29.1680,35.9728][int(j)-1])<.001
    out=dict(device=t.cuda.get_device_name(),n=len(y),metrics=means,
        retention=(means['RM_RM'][0]-means['MM_MM'][0])/(means['RR_RR'][0]-means['MM_MM'][0]),
        peak=t.cuda.max_memory_allocated())
    for key in ['RR_RR','RM_RM']:
        out[key]={k:interval(full[key][:,0]-v[:,0],y) for k,v in full.items() if k!=key}
    print(j,{k:round(a[0],3) for k,a in means.items()})
    save('word_order',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
