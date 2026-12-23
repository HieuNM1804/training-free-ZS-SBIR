"""Matched 2 x 2 tests after independent inference. Never modifies retrieval."""
from .radial import io, np, torch as t
from . import role_preference as pref
from . import native_ties as nt, refine_measure as rm

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    s=t.tensor(r['s'],device='cuda',dtype=t.long)
    ids,k,n=s.unique(return_inverse=True,return_counts=True)
    y=t.tensor(r['g'],device='cuda',dtype=t.long)[s]
    assert len(ids)==2500 and len(s)==14179
    w=1/n[k].double();scores=[]
    tags=['R','fixed','CLS','z']
    for tag in tags:
        z=t.cat([a[:,ids] for a in pref.scores(tag,c,T,mu)]).double()
        print(tag,z.shape,flush=True);scores.append(z)
    assert z.min()>0
    tags.append('logz');scores.append(z.log());V=t.stack(scores,-1)
    ix=t.arange(len(s),device='cuda');own=V[ix,k]
    rows=V.new_zeros(625,6,11)
    for j in range(0,len(s),64):
        i=ix[j:j+64,None];a,b=t.where((s[i]!=s[None,:]) & (i>ix[None,:]));a=a+j
        u=own[a]-V[a,k[b]];v=own[b]-V[b,k[a]]
        r0,fix,cls,z0,logz=((u*v)<0).unbind(1);assert t.equal(logz,z0)
        g=t.stack((t.ones_like(z0),z0,r0,z0&r0,cls&r0,z0&r0&cls),1)
        m=t.cat((t.ones_like(u[:,:1]),.5+.5*(u+v).sign(),.5+.25*(u.sign()+v.sign())),1)
        rows.index_add_(0,25*y[a]+y[b],(g*(w[a]*w[b])[:,None])[:,:,None]*m[:,None])
    rows=rows.reshape(25,25,6,11);rows=(rows+rows.transpose(0,1))/2
    assert abs(float(rows[:,:,0,0].sum())-3123750)<1e-4
    np.savez_compressed(io.OUT/'role_pairrecover.npz',x=rows.cpu().numpy(),tags=tags,
        code=io.sha(__file__),pref=io.sha(pref.__file__),rm=io.sha(rm.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),ck=r['ck'],gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
