"""Does a local word response point to the position whose physical erasure lowers its probability most?"""
from direct_core import t,np,post
from proposal_bounds import nominate
from fill_choice_encode import visual
from stroke_erase import erase

TAGS=('test','any','local','no_top','shuffle','order','always')


def permits(q,V,E,active,T):
    # local receives the FP head contribution at a single token after contextualization.
    n,d=q.shape
    idx,cell=t.where(active)
    L=q.new_full((n,49,d),-1.)
    U=q.new_full((n,49,d),2.)
    if len(idx):
        L[idx,cell]=post(V[idx,cell].double(),T)
        U[idx,cell]=post(E[idx,cell].double(),T)
    tval,tidx=L.topk(33,dim=-1)
    assert not ((tval[:,:,31]==tval[:,:,32])&active).any()
    best,wi=L.max(1)
    low,drop=U.min(1)
    seen=active.any(1,keepdim=True)
    local=seen&(best>=tval[:,:,31].gather(1,wi))
    any_top=t.zeros((n,d),device=q.device,dtype=t.int32)
    any_top.scatter_add_(1,tidx[:,:,:32].flatten(1),active[:,:,None].expand(-1,-1,32).flatten(1).int())
    assert not (local&(any_top==0)).any()
    cap=nominate(q)[0][:,-1:]
    eligible=q<cap
    match=(wi==drop)&(low<q)
    test=eligible&local&match
    choices=t.arange(49,device=q.device).expand(n,-1)
    pos=choices.masked_fill(~active,49).sort(1).values
    rank=active.long().cumsum(1)-1
    perm=np.tile(np.arange(49),(50,1))
    for i in range(1,50):perm[i,:i]=np.random.default_rng(42).permutation(i)
    sh=t.tensor(perm,device=q.device,dtype=t.long)[active.sum(1)]
    moved=pos.gather(1,sh.gather(1,rank.clamp_min(0)))
    assert t.equal(moved.masked_fill(~active,49).sort(1).values,pos)
    shuffle=(moved.gather(1,drop)==wi)&(low<q)
    allowed=eligible&local
    q_sorted=q.masked_fill(~allowed,-1).argsort(dim=1,descending=True,stable=True)
    k=test.sum(1,keepdim=True)
    order=t.empty_like(test).scatter_(1,q_sorted,t.arange(d,device=q.device)[None,:]<k)
    assert t.equal(order.sum(1),test.sum(1)) and not (order&~allowed).any()
    return dict(test=test,any=eligible&(any_top>0),local=allowed,no_top=eligible&match,
         shuffle=allowed&shuffle,order=order,always=eligible)


def uplift(q,P,packed,masks):
    b,ix=packed
    cap=nominate(q)[0][:,-1:]
    before=q@P.T
    amount=(cap[:,None]-q[:,ix]).clamp_min_(0).mul_(b)
    return before,{k:before+(amount*z[:,ix]).amax(2) for k,z in masks.items()}


def pixels(v,raw,T):
    response=[]
    def collect(_,args,out):
        if out.ndim==3:response.append(out)
    b=v.transformer.resblocks[11]
    hook=b.ln_1.register_forward_hook(collect)
    try:q=visual(v,raw)[1]
    finally:hook.remove()
    assert len(response)==1
    z=response[0][1:].transpose(0,1)
    fn=t.nn.functional
    msg=fn.linear(fn.linear(z,b.attn.in_proj_weight.chunk(3)[2]),b.attn.out_proj.weight)
    loc=fn.normalize(((msg-msg.mean(-1,keepdim=True))*v.ln_post.weight)@v.proj,dim=-1)
    _,E,A,_=erase(v,raw)
    x=post(q.double(),T)
    return x,permits(x,loc,E,A,T)['test']
