"""Signed agreement of the direct last-block writes along a two-word contrast."""
from .role_bpolar import source,t,np,io,nt,wb,normalize,os,metric,pv
from torch.nn import functional as F

def axis(m,words):
    if m is None:return words.double()
    x=(words*m.input_scale)@m.input_basis.T
    for a in [m.common,m.domain]:x=x-(x@a)@a.T
    return x

def spatial(reader,axes):
    v=reader.visual;last=reader.blocks[-1];att=last.attn
    rad=(np.arange(49)//7-3)**2+(np.arange(49)%7-3)**2
    mask=t.tensor(rad[:,None]==rad,device='cuda').double();pool=mask/mask.sum(1,True)
    rng=np.random.default_rng(42);perm=np.tile(np.arange(49),(12,1))
    for a in perm:
        for r in np.unique(rad):
            j=np.flatnonzero(rad==r);a[j]=rng.permutation(j)
    perm=t.from_numpy(perm).long().cuda()
    def cross(x):
        z=x-x@pool
        return (z.sum(1).square().sum(1)-z.square().sum((1,2)))/2
    def signed(x):return cross(x.relu())-cross((-x).relu())
    stats=[];checks=[];start=0
    for z in wb.image_states(reader,io.paths()[0]):
        h=reader.blocks[-2](z);b=h.size(1);a=axes[start:start+b];start+=b
        q,k,w=[x.transpose(0,1).reshape(b,50,12,64).transpose(1,2).double() for x in F.linear(last.ln_1(h),att.in_proj_weight,att.in_proj_bias).chunk(3,-1)]
        alpha=((q[:,:,:1]@k.mT)/8).softmax(-1).squeeze(2)
        out=a@v.proj.T.double()*v.ln_post.weight.double();out-=out.mean(1,True)
        c=(out@att.out_proj.weight.double()).reshape(b,12,64)
        d=alpha*(w@c.unsqueeze(-1)).squeeze(-1)
        # Independent reconstruction of the signed total incl. CLS, excluding output bias.
        full=F.linear((alpha.unsqueeze(2)@w).reshape(b,768),att.out_proj.weight.double())
        err=((full*out).sum(1)-d.sum((1,2))).abs().max()
        d=d[:,:,1:];A=alpha[:,:,1:];aonly=A/A.sum(2,True)*d.sum(2,True)
        same=signed(d);mixed=d.gather(2,perm.expand(b,-1,-1))
        checks.append(t.stack([err,(same+signed(-d)).abs().max(),(same-signed(d[:,:,perm[0]])).abs().max(),(d.sum(2)-mixed.sum(2)).abs().max()]))
        stats.append(t.stack([same,signed(mixed),signed(aonly),d.sum((1,2))],1))
    assert start==len(axes)
    errors=t.stack(checks).amax(0).cpu().numpy();print(errors,flush=True)
    assert errors.max()<1e-8
    return t.cat(stats).cpu().numpy(),errors,perm.cpu().numpy()

@t.inference_mode()
def run(k):
    reader=wb.setup();r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']]
    q,g=[c[x].cuda() for x in 'qg'];m=pv.rebuild(*c['W']) if k=='B' else None
    if m:
        L=source(m,q);words=m.atoms;G=g
    else:
        words,photo=c['N'].cuda();L=100*(q@words.T);G=nt.ns.describe(g,photo)[0]
    val,idx=L.topk(2,1);a=axis(m,words[idx[:,0]]-words[idx[:,1]])
    assert (q.double()*a).sum(1).min()>-1e-5
    P=L.softmax(1);alt=P.scatter(1,idx,P.gather(1,idx).flip(1))
    Q=pv.query(m,q,601,30.) if m else P
    U=normalize(alt@m.output_atoms,dim=1).float() if m else alt
    def score(x):
        res=[]
        for j in range(0,len(x),64):
            sl=slice(j,j+64);s=(x[sl]@G.T).cpu();res.append(metric.evaluate.batched_metrics(s,y[sl],lab,0,100))
        return t.cat(res).numpy()
    met=np.stack([score(X) for X in [Q,U]])
    print('both',met.astype(float).mean(1),np.maximum(*met[:,:,0]).mean(),flush=True)
    stats,err,perm=spatial(reader,a)
    np.savez_compressed(io.OUT/('role_'+k.lower()+'signmap.npz'),met=met,stats=stats,err=err,perm=perm,idx=idx.cpu().numpy(),gap=(val[:,0]-val[:,1]).cpu().numpy(),ref=io.sha(io.OUT/'native_support.npz'),code=io.sha(__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,ev=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run('B')
