"""Fully crossed visual domain and language role, using disjoint reference panels."""
from pathlib import Path
from .role_rivalorder import t, np, io, nt, rm, rs


def vectors(loss,inv,cl):
    # loss [4 cells,4 panels,queries,classes]
    mask = cl[inv][:,None]!=t.arange(loss.size(-1))
    u = loss-mask*(loss.sum(-1,keepdim=True)/mask.sum(1)[:,None])
    sd,sf,pd,pf = u
    vis = ((pd-sd)+(pf-sf))/2
    lang = ((sf-sd)+(pf-pd))/2
    return t.stack([vis,lang,pf-sd,pd-sf,pf-pd-sf+sd,pd-sd,pf-sf])


def aggregate(loss,inv,cl):
    x = vectors(loss,inv,cl)
    stats = t.stack([rs.summarize(x[:,j],x[:,j+1],inv,cl) for j in [0,2]])
    average = t.stack([rs.means(rs.means(row,inv,len(cl)),cl,len(cl.bincount())) for row in loss])
    # (v+t)^2 + (v-t)^2 = 2v^2 + 2t^2 holds for each cross-panel product too.
    t.testing.assert_close(stats[:,2]+stats[:,3],2*(stats[:,0]+stats[:,1]),rtol=0,atol=1.e-11)
    return average,stats


@t.inference_mode()
def run(path=__file__,qrole=0):
    io.setup()
    t.set_num_threads(2)
    ref,cache = nt.cached()
    T,mu = rm.bank(cache)
    q = rm.embed(cache['q'].cuda(),T[qrole],mu,False)
    assert q.shape==(14179,33121)
    raw = []
    for key in ['q','g']:
        for role in [0,1]:
            refvec = rm.embed(cache[key].cuda(),T[role],mu,False)
            score = t.cat([(u@refvec.T).cpu() for u in q.split(64)])
            assert score.isfinite().all() and (score>=0).all()
            raw.append(score)
            print(qrole,key,role,list(score.shape),flush=True)
            del refvec
    _,lab,src = io.labels()
    ids,inv = src.unique(return_inverse=True)
    cl = lab[ids]
    assert len(cl)==2500 and cl.bincount().eq(100).all()
    a,b = [rs.divide(cl,i) for i in [42,43]]
    splits = t.stack([a,1-a,b,1-b])
    errors,out = [],[]
    for j,s in enumerate(raw):
        value,e = rs.profile(s if j<2 else s[:,ids],inv,inv if j<2 else t.arange(len(ids)),cl,splits)
        out.append(value)
        errors.append(e)
    panel,stats = aggregate(t.stack(out),inv,cl)
    print('A',100*(1-panel.sum(-1).mean((1,2))),'K',stats[:, :, :,0].mean(2),flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),panel=panel.numpy(),stats=stats.numpy(),
                        role=qrole,err=errors,splits=splits.numpy(),src=src.numpy(),g=lab.numpy(),
                        code=io.sha(path),body=io.sha(__file__),rs=io.sha(rs.__file__),
                        rm=io.sha(rm.__file__),nt=io.sha(nt.__file__),cache=ref['cache'],
                        ck=io.visual.CHECKPOINT_SHA,gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
