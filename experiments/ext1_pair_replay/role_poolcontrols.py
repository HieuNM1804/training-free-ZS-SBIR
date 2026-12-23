"""Preserve every rank and measure positive-set composition for frozen readouts."""
from .radial import io,torch as t,np,metric
from . import native_ties as nt,refine_measure as rm,role_preference as pref

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    g=t.from_numpy(r['g']).long();y=g[r['s']];assert (len(y),len(g))==(14179,17100)
    sums=[];err=0.
    src=t.from_numpy(r['s']).long();has=src.bincount(minlength=len(g))>0
    assert (g[has].bincount()==100).all()
    names=['B1','product','fixed','R','z']
    for key in names:
        rows=[];l=0
        seq=pref.scores(key if key!='product' else 'B1',c,T,mu)
        if key=='product':seq=(a*b for a,b in zip(seq,pref.scores('W0',c,T,mu),strict=True))
        for block in seq:
            sl=slice(l,l+len(block));l+=len(block);v=block.cpu();m=metric.evaluate.batched_metrics(v,y[sl],g,0,100)
            order=((v+1)*.5).clamp(min=t.finfo(v.dtype).eps,max=1.).topk(len(g),1,sorted=True).indices
            hit=g[order]==y[sl,None];a=hit&has[order];b=hit&~has[order];own=order==src[sl,None]
            assert (a.sum(1)==100).all() and b.sum(1).min()>0
            prec=hit.cumsum(1).double()/t.arange(1,len(g)+1)
            def avg(z,mask):return (z*mask).sum(1)/mask.sum(1)
            positions=t.arange(len(g)).expand_as(order)
            rank=t.empty_like(order).scatter_(1,order,positions)
            later=rank>rank.gather(1,src[sl,None])
            same=g==y[sl,None];A1=same&has;B1=same&~has
            assert not later.gather(1,src[sl,None]).any()
            def count(mask):return (later&mask).sum(1).double()
            cross=avg((a&~own).cumsum(1),b)/99
            ap=avg(prec,hit);err=max(err,float((m[:,0]-ap).abs().max()));assert err<1e-6
            rows.append(t.stack([ap,avg(prec,a),avg(prec,b),count(A1)/99,count(B1)/b.sum(1),cross,count(same)/(hit.sum(1)-1)],1))
        h=t.cat(rows);assert l==len(y)
        sums.append(h.numpy().astype('float32'));print(key,h.mean(0),err,flush=True)
    np.savez_compressed(io.OUT/'role_poolcontrols.npz',sums=sums,names=names,n=y.bincount().numpy(),err=err,ck=r['ck'],code=io.sha(__file__),pref=io.sha(pref.__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
