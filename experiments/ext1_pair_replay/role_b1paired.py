"""Disjoint-source, two-way analysis. All official retrieval uses the complete gallery."""
from pathlib import Path
from .role_b1inverse import io,t,nt,pv,np
from . import role_b1inverse as inv, role_rivalshift as rs


def weighted_ap(score,c,y,w):
    # Include every tied item when evaluating a threshold.
    val,idx = score.sort(dim=1,descending=True,stable=True)
    rev = (-val).contiguous()
    end = t.searchsorted(rev,rev,right=True)-1
    mass = w[idx]
    pos = mass*(y[idx]==c[:,None])
    prec = pos.cumsum(1)/mass.cumsum(1)
    return (pos*prec.gather(1,end)).sum(1)/pos.sum(1)


def name_ap(r,y,w):
    # Reuse one ordering per name across the 25 diagnostic labels.
    val,idx = r.T.sort(dim=1,descending=True,stable=True)
    rev = (-val).contiguous()
    end = t.searchsorted(rev,rev,right=True)-1
    mass = w[idx]
    seen = mass.cumsum(1)
    cls = y[idx]
    by = []
    for c in range(int(y.max())+1):
        pos = mass*(cls==c)
        prec = pos.cumsum(1)/seen
        by.append((pos*prec.gather(1,end)).sum(1)/pos.sum(1))
    return t.stack(by)


def stats(q,x,table,r,y,w):
    order = q.argsort(dim=1,descending=True,stable=True)
    val = table[x].gather(1,order)
    best = val.cummax(1).values
    maxval = best[:,-1]
    logk = t.arange(1,q.size(1)+1,device=q.device,dtype=t.double).log()
    regret = ((maxval[:,None]-best[:,:-1])*logk.diff()).sum(1)/logk[-1]
    full = t.cat([weighted_ap(z@r.T,l,y,w) for z,l in zip(q.split(256),x.split(256))])
    H = val[:,0]
    err = (weighted_ap(r[:,order[:64,0]].T,x[:64],y,w)-H[:64]).abs().amax()
    return t.stack([H,full,maxval,regret],1),float(err)


def read(tag,arrays,text,model):
    output = []
    for j,img in enumerate(arrays):
        if tag=='B1':
            q = inv.source(model,img).softmax(1)
            r = img.double()@model.output_atoms.T
        else:
            role = j if tag=='W' else {'D':0,'F':1}[tag]
            q = (100*(img@text[role].T)).softmax(1).double()
            r = q
        output.append((q,r))
    return output


def panel_scores(code,ids,s,cl,side):
    ids,s,cl,side = (a.cuda() for a in (ids,s,cl,side))
    indices = [s,t.arange(len(cl),device='cuda')]
    code = [code[0],(code[1][0][ids],code[1][1][ids])]
    out = t.zeros(2,2,2,25,4,dtype=t.double,device='cuda')
    errors = []
    for h in (0,1):
        for j,ref in enumerate(indices):
            select = side[ref]!=h
            r = code[j][1][select]
            rows = ref[select]
            y = cl[rows]
            w = rows.bincount()[rows].double().reciprocal()
            assert abs(float(w.sum())-1250)<1.e-8
            atom = name_ap(r,y,w)
            for i,query in enumerate(indices):
                take = side[query]==h
                q = code[i][0][take]
                ix = query[take]
                x = cl[ix]
                m = ix.bincount()[ix].double().reciprocal()
                assert abs(float(m.sum())-1250)<1.e-8
                v,err = stats(q,x,atom,r,y,w)
                errors.append(err)
                for c in range(25):
                    mask = x==c
                    out[h,i,j,c] = (v[mask]*m[mask,None]).sum(0)/50
    assert max(errors)<1.e-9 and out.isfinite().all()
    return out.cpu().numpy(),max(errors)


@t.inference_mode()
def run(path=__file__,part=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    images = (c['q'].cuda(),c['g'].cuda())
    W = c['W'].cuda()
    model = pv.rebuild(*c['W'])
    tags = [('B1','W'),('D','F')][part]
    codes = [read(tag,images,W,model) for tag in tags]
    _,lab,src = io.labels()
    ids,s = src.unique(sorted=True,return_inverse=True)
    cl = lab[ids]
    assert len(ids)==2500 and (cl.bincount()==100).all()
    halves = [rs.divide(cl,seed) for seed in (42,43)]
    tables,errors = [],[]
    for name,code in zip(tags,codes):
        for half in halves:
            x,err = panel_scores(code,ids,s,cl,half)
            print(name,err,(100*x.mean((0,3))[:,:,0]).round(4),flush=True)
            errors.append(err)
            tables.append(x)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),part=part,tags=tags,
        halves=t.stack(halves).numpy(),tables=tables,errors=errors,g=lab.numpy(),src=src.numpy(),
        ck=io.visual.CHECKPOINT_SHA,nt=io.sha(nt.__file__),inv=io.sha(inv.__file__),
        pv=io.sha(pv.__file__),rs=io.sha(rs.__file__),ref=io.sha(io.OUT/'native_support.npz'),
        cache=ref['cache'],code=io.sha(path),body=io.sha(__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
