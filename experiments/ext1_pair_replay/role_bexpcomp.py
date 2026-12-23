"""Ext-1 representation probe. Groups only enter after per-image readouts."""
from .role_b1inverse import source,pv,io,t,np,nt,normalize
from pathlib import Path
import os

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2);r,c=nt.cached();tag=Path(__file__).stem;B=tag=='role_bexpcomp'
    q,g=[c[k].cuda() for k in ('q','g')];X,T=c['W' if B else 'N'].cuda()
    m=pv.rebuild(*c['W']) if B else None
    def bank(x,role):
        z=t.empty(len(x),len(X),device='cuda')
        for l in range(0,len(x),64):
            h=slice(l,l+64);v=x[h]
            logit=source(m,v) if B and role==0 else 100*(v@(T if role else X).T)
            z[h]=logit.softmax(1).float()
        return z
    P=bank(q,0);G=bank(g,1);w,ids=P.max(1)
    nh=io.OUT/('role_bnoun.npz' if B else 'role_nnoun.npz');old=np.load(nh)
    assert np.array_equal(ids.cpu().numpy(),old['idx'])
    assert np.max(abs(w.cpu().numpy()-old['weight']))<1e-6
    s=t.from_numpy(r['s']).cuda().long();y=t.from_numpy(r['g']).cuda().long()[s]
    rng=np.random.default_rng(42);alt=np.arange(len(y));v=r['s']
    for a in np.unique(v):
        I=rng.permutation(np.flatnonzero(v==a));alt[I]=np.roll(I,1)
    alt=t.from_numpy(alt).cuda();assert t.equal(s[alt],s)
    result=t.zeros((len(y),2,6),device='cuda',dtype=t.double);cnt=t.zeros((len(y),2),device='cuda',dtype=t.long)
    checked=0;err=0.
    for k in ids.unique():
        z=t.where(ids==k)[0];labels=y[z];src=s[z]
        if len(z)<3 or labels.min()==labels.max():continue
        valid=alt[z]!=z;pos=(labels[:,None]==labels)&(src[:,None]!=src)&valid;neg=(labels[:,None]!=labels)&valid
        counts=t.stack([pos.sum(1),neg.sum(1)],1);cnt[z]=counts
        if not pos.any():continue
        def rep(H,V,photo):
            if B and not photo:l=source(m,V).float()
            else:l=100*(V@(T if photo else X).T)
            return (normalize(V,dim=1),normalize(l-l.mean(1,True),dim=1),normalize(H,dim=1),H)
        a,b,c0,e=rep(P[z],q[z],False)
        for role,(i,j0,k0,mass) in enumerate([rep(P[alt[z]],q[alt[z]],False),rep(G[src],g[src],True)]):
            scores=[a@i.T,b@j0.T,c0@j0.T,b@k0.T,c0@k0.T,e@mass.T]
            for j,h in enumerate(scores):
                ordered=h.masked_fill(~neg,t.inf).sort(1).values
                left=t.searchsorted(ordered,h.contiguous());right=t.searchsorted(ordered,h.contiguous(),right=True)
                result[z,role,j]=((left+right)*pos).sum(1).double()/(2*counts.prod(1).clamp_min(1))
                if checked<180:
                    row=int(t.where(pos.any(1))[0][0]);u=h[row,pos[row]];v=h[row,neg[row]]
                    ref=((u[:,None]>v).double()+.5*(u[:,None]==v).double()).mean()
                    err=max(err,float(abs(ref-result[z[row],role,j])));checked+=1
    mask=cnt.prod(1)>0;print('checked',checked,err,int(mask.sum()),result[mask].mean(0));assert checked>0 and err<1e-10
    np.savez_compressed(io.OUT/(tag+'.npz'),score=result.cpu().numpy(),cnt=cnt.cpu().numpy(),err=err,checked=checked,code=io.sha(__file__),ref=io.sha(nh),base=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
