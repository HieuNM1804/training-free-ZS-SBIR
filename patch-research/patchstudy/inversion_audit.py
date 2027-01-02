"""Score every query before attaching a name or measuring an inversion."""
from direct_core import init,save,features,t,np,labels,post,verified
from direct_verify import replay
from ranking_depth import measure
from inversion_terms import allocate,summarize,tags,PRIMARY
from pathlib import Path
import json,time


def exact32(z):
    vals=z.topk(33,dim=1).values
    return vals[:,31].contiguous(),int((vals[:,31]==vals[:,32]).sum())


@t.inference_mode()
def run(j):
    t0=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    names,L,Y,pi=labels(j)
    ranks={k:t.empty((len(Y),len(L)),dtype=t.float32) for k in ('fp','p376','two')}
    rows={k:[] for k in ranks}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        q=post(Q[sl].double(),T)
        for k,s in [('fp',F[sl]@H.T),('p376',q@P.T),('two',((q+post(Z[sl].double(),T))*.5)@P.T)]:
            a,r=measure(s[:,pi],L,Y[sl],True)
            ranks[k][sl]=r
            rows[k].append(a)
    rows={k:t.cat(v) for k,v in rows.items()}
    print('rankings locked',j,round(time.monotonic()-t0,2))
    ids,hashes['mapping']=tags(names,T.device)
    fn='error_triad_'+j+'.json'
    hashes[fn]=verified((fn,'error_triad'))
    old=json.loads(Path(fn).read_bytes())
    use=ids.clamp_min(0)
    pt,npt=exact32(P)
    pt=pt[pi]
    p=P[:,use][pi].contiguous()
    c=(90*B.double()@(T[use]-T.mean(0)).T)[pi].contiguous()
    f=t.cat([post(x.double(),T)[:,use] for x in H.split(384)])[pi].contiguous()
    del P
    data={k:{depth:[] for depth in ('all','200')} for k in ('p376','two')}
    ties=dict(p=npt,p376=0,two=0)
    checks=dict(total=0.,literal=0.,triad=0.)
    for i in range(0,len(Y),128):
        sl=slice(i,i+128)
        r=ranks['fp'][sl].cuda()
        raw=post(Q[sl].double(),T)
        for k,s in [('p376',raw),('two',(raw+post(Z[sl].double(),T))*.5)]:
            qt,e=exact32(s)
            ties[k]+=e
            a=s[:,use].contiguous()
            order=ranks[k][sl].cuda().argsort(dim=1,descending=True)
            for idx,depth in enumerate(('all','200')):
                h=order if idx==0 else order[:,:200].contiguous()
                amounts,err=allocate(h,Y[sl],L,ids,a,p,c,f,qt,pt,r,i==0)
                checks['literal']=max(checks['literal'],err)
                checks['total']=max(checks['total'],float((amounts[:,PRIMARY].sum(1)+rows[k][sl,idx]-100).abs().max()))
                assert checks['total']<1e-7
                data[k][depth].append(amounts)
        if i%4096==0:print(j,i,checks,round(time.monotonic()-t0,2))
    result={}
    for k in data:
        result[k]={}
        for depth,a in data[k].items():
            summary=summarize(t.cat(a).numpy(),Y.cpu().numpy())
            result[k][depth]=summary
            for field in ['111','011','unmapped','tie']:
                err=abs(old[depth]['methods'][k]['loss'][field][0]-summary[field][0])
                checks['triad']=max(checks['triad'],err)
            assert checks['triad']<1e-7
            print(j,k,depth,[round(summary['111_'+s][0],4) for s in ['target','competitor','other','other_both','target_center']])
    kd=replay(j,rows,ranks,L,Y)
    metrics={k:x.mean(0)[[int(j)-1,int(j)+1,4,5,11]].tolist() for k,x in rows.items()}
    save('inversion_audit',j,dict(metrics=metrics,checks=checks,results=result,ties=ties,inputs=hashes,
        workers=3,peak=t.cuda.max_memory_allocated(),seconds=time.monotonic()-t0,
        device=t.cuda.get_device_name(),kd=kd))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
