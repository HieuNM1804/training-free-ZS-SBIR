"""Diagnostic pair margins on independent halves. Never use the label oracle at inference."""
from pathlib import Path
from .role_b1inverse import t,io,np,nt,pv,normalize
from . import role_b1inverse as inv,role_b1paired as paired,role_writebind as wb


def compare(m,w):
    # m[query class, competing name, query example], diagonal names define positives.
    k = m.shape[0]
    a = t.arange(k,device=m.device)
    gap = m[a,a][:,None,:]-m
    positive = gap
    negative = -gap.transpose(0,1)
    correct = ((gap.sign()+1)*w[:,None,:]).sum(-1)/2
    balanced = (correct+correct.T)/2
    v,idx = negative.sort(dim=-1,stable=True)
    wt = t.gather(w[None,:,:].expand_as(v),2,idx)
    cdf = t.nn.functional.pad(wt.cumsum(2),(1,0))
    l = t.searchsorted(v,positive.contiguous(),right=False)
    r = t.searchsorted(v,positive.contiguous(),right=True)
    auc = ((cdf.gather(2,l)+cdf.gather(2,r))*w[:,None,:]).sum(2)/2
    assert (auc-auc.T).abs().max()<1.e-9
    return t.stack([balanced,auc],-1)


def panel(obs,idx,refclass):
    rows = [t.where(refclass==i)[0] for i in range(25)]
    n = max(len(r) for r in rows)
    ids = t.zeros((25,n),device=obs.device,dtype=t.long)
    w = t.zeros_like(ids,dtype=t.double)
    counts = idx.bincount()
    for k,r in enumerate(rows):
        ids[k,:len(r)] = r
        w[k,:len(r)] = 1./(50*counts[idx[r]].double())
    assert (w.sum(1)-1).abs().max()<1.e-9
    return compare(obs[ids].transpose(1,2).contiguous(),w)


def scores(img,states,m,W,reader):
    v = reader.visual
    out = []
    for k in (21,22,23,24):
        x = t.cat([normalize(v.ln_post(a.cuda())@v.proj,dim=-1) for a in states[:,k].split(64)])
        if k==24:
            assert t.equal(x,img)
        out.append(t.stack([inv.source(m,x),100*(x@W.T).double()]))
    return t.stack(out)


@t.inference_mode()
def run():
    reader = wb.setup()
    ref,c = nt.cached()
    model = pv.rebuild(*c['W'])
    W = c['W'].cuda()
    logs,states = [],[]
    for role,name in enumerate(['q','g']):
        path = io.META/('trace601_'+name+'.pt')
        old = np.load(io.OUT/('role_b1trace'+('_photo' if role else '')+'.npz'))
        assert old['states']==io.sha(path)
        states.append(str(old['states']))
        data = t.load(path,mmap=True,weights_only=True)
        logs.append(scores(c[name].cuda(),data,model,W[role],reader))
    g = c['g'].cuda()
    responses = (g.double()@model.output_atoms.T,(100*(g@W[1].T)).softmax(1).double())
    # All 601 columns for all images are fixed. Attach classes solely for comparison.
    _,lab,src = io.labels()
    ids,invsrc = src.unique(sorted=True,return_inverse=True)
    cl = lab[ids]
    splits = [paired.rs.divide(cl,seed) for seed in (42,43)]
    ids,invsrc,cl = (x.cuda() for x in [ids,invsrc,cl])
    sets = [invsrc,t.arange(len(cl),device='cuda')]
    logs[1] = logs[1][:,:,ids]
    rows,duplicate = [],[]
    for half in splits:
        half = half.cuda()
        for h in (0,1):
            target = half==h
            for j in (0,1):
                r = responses[j][ids[~target]]
                best = paired.name_ap(r,cl[~target],t.ones(len(r),device=r.device,dtype=t.double)).argmax(1)
                duplicate.append(int(25-best.unique().numel()))
                for role,s in enumerate(sets):
                    keep = target[s]
                    z = s[keep]
                    assert z.unique().numel()==1250 and half[z].eq(h).all()
                    x = logs[role][:,j,keep][:,:,best]
                    res = t.stack([panel(obs,z,cl[z]) for obs in x])
                    rows.append(res.cpu().numpy())
            print(h,duplicate[-2:],flush=True)
    np.savez_compressed(io.OUT/'role_b1auc.npz',tables=rows,duplicates=duplicate,states=states,
        halves=t.stack(splits).numpy(),src=src.numpy(),g=lab.numpy(),ref=io.sha(io.OUT/'native_support.npz'),
        code=io.sha(__file__),nt=io.sha(nt.__file__),pv=io.sha(pv.__file__),inv=io.sha(inv.__file__),
        source=io.sha(paired.__file__),rs=io.sha(paired.rs.__file__),wb=io.sha(wb.__file__),
        ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
