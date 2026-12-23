"""Control for jointhead. Change only the correspondence of the latent selectors."""
from . import role_jointhead as jh, role_secant as se
from .radial import io, torch as t, np, metric, freeze, signed_root, normalize


def chosen(a,v,check):
    a=a/a.sum(2,keepdim=True)
    sr,idx=a.sort(dim=2,descending=True,stable=True)
    vr=v.gather(2,idx[...,None].expand_as(v))
    h,k=t.triu_indices(12,12,1,device='cuda')
    rank=idx.argsort(2)
    mean=lambda p,q: (p.unsqueeze(-2)@q).squeeze(-2)
    independent=(a[:,h]*a[:,k]).sum(2)
    ind_rank=(sr[:,h]*sr[:,k]).sum(2)
    if check:
        t.testing.assert_close(mean(sr,vr),mean(a,v),atol=1e-10,rtol=1e-10)
        t.testing.assert_close(jh.moment(v,a,False)[0],jh.moment(vr,sr,False)[0],atol=1e-10,rtol=1e-10)
    A=jh.joint(a[:,h],a[:,k])
    B=jh.joint(sr[:,h],sr[:,k])
    def diag(Q):
        return Q.diagonal(dim1=-1,dim2=-2).sum(2)
    def equiv(Q,i,j):
        return Q.gather(-1,i.gather(2,j).unsqueeze(-1)).squeeze(3).sum(2)
    # A axes are positions. For position i of h, find k's position with h's rank.
    pos=t.stack([independent,diag(A),equiv(B,rank[:,k],idx[:,h])],2)
    order=t.stack([ind_rank,equiv(A,idx[:,k],rank[:,h]),diag(B)],2)
    counts=(sr.diff(dim=2)==0).double().mean((1,2))
    res=t.cat([pos.mean(1),order.mean(1),counts[:,None]],1)
    M,err=jh.moment(vr,sr,True,check)
    return M,err,res


def stream(role,ij,sc,summary,errors,refs):
    val,obs,op,meta=freeze.cached(role)
    refs.append(meta['sha256'])
    W=freeze.linear(t.eye(768,device='cuda',dtype=t.double),
                    {k:x.double() for k,x in op.items()}).reshape(12,64,512)
    rows=[];err=[]
    for i in range(0,len(val),32):
        sl=slice(i,i+32)
        m,e,r=chosen(obs['attention'][sl].cuda().double(),val[sl].cuda().double()@W,i==0)
        err.append(e);rows.append(r)
        yield i,normalize(signed_root(m[:,ij[0],ij[1]])*sc).float()
    summary.append(t.cat(rows).mean(0).cpu().numpy())
    errors.append(t.stack(err).max().item())


@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3)
    ij=t.triu_indices(512,512,device='cuda')
    sc=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=t.empty(17100,len(sc),device='cuda')
    summary,errors,refs=[],[],[]
    for i,z in stream('photo',ij,sc,summary,errors,refs):
        bank[i:i+len(z)]=z
    assert i+len(z)==17100
    print('gallery',summary,flush=True)
    scores=t.empty(14179,17100)
    for i,z in stream('sketch',ij,sc,summary,errors,refs):
        scores[i:i+len(z)]=(z@bank.T).cpu()
    assert i+len(z)==14179 and max(errors)<1e-8 and scores.abs().max()<=1
    a=se.assess(scores,'rank')
    _,labels,s=io.labels();y=labels[s].long()
    vals=[]
    for i in range(0,len(y),64):
        sl=slice(i,i+64)
        m=metric.evaluate.batched_metrics(scores[sl],y[sl],labels,200,200)
        ref=metric.metrics.evaluate_batch([(scores[sl][-1],y[sl][-1])],labels,200,200)
        assert (m[-1]-ref[0]).abs().max()<1e-6
        vals.append(m.double())
    extra=t.zeros(25,2,dtype=t.double).index_add_(0,y,t.cat(vals)).numpy()
    np.savez_compressed(io.OUT/'role_jointrank.npz',a=a,extra=extra,stats=summary,errors=errors,ph=refs[0],sk=refs[1],
                        joint=io.sha(jh.__file__),ck=io.visual.CHECKPOINT_SHA,code=io.sha(__file__),sec=io.sha(se.__file__),
                        ev=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())

if __name__=='__main__':
    run()
