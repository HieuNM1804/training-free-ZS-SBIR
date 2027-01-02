"""Post-hoc cutoff sensitivity of the same 49 visual patches. Selection uses labels."""
from oracle_text_scores import (Path,time,json,t,np,load_inputs,checksum,init,save)
from oracle_text_report import bootstrap,metrics


def both(s,L,y,samples):
    o=s.argsort(dim=1,descending=True,stable=True)
    h=L[o]==y[:,None]
    c=h.cumsum(1,dtype=t.int32)
    r=t.arange(1,len(L)+1,device=s.device,dtype=t.double)
    term=h*c/r
    a=100*term.sum(1)/c[:,-1]
    b=100*term[:,:200].sum(1)/c[:,199].clamp_min(1)
    if samples is not None:
        rank=t.empty_like(o[:49],dtype=t.float32)
        rank.scatter_(1,o[:49],r.float().expand_as(rank))
        samples.append(((1-rank/(len(L)+1)).cpu(),y[:49].cpu(),a[:49].cpu(),b[:49].cpu()))
    return t.stack([a,b],1).view(-1,51,2)[:,1:50]


def audit(samples,L):
    scores,ys,a,b=[t.cat(z) for z in zip(*samples)]
    errors=[]
    for cut,truth in [(0,a),(200,b)]:
        batches=metrics.metric_batches(zip(scores,ys),L.cpu(),cut,200 if cut else 100,6)
        errors.append(float(abs(100*t.cat(list(batches))[:,0].double()-truth).max()))
    assert max(errors)<.001
    return dict(n=len(ys),max_errors=errors)


def report(a,x,y):
    # Always evaluate held images by the original split-specific text AP.
    n=len(a)
    r=np.arange(n)
    win=a.argmax(1)
    full=win[:,0]
    cap=win[:,1]
    tie=(a[:,:,1]==a[:,:,1].max(1,keepdims=True)).sum(1)>1
    delta=x[r,full,0]-x[r,cap,0]
    gap=x[:,:,0].max(1)-x[r,cap,0]
    out={}
    for name,w in [('all',y>=0),('tie',tie),('unique',~tie)]:
        cl=y[w]
        ci=bootstrap(cl)
        u,v=x[r,full][w],x[r,cap][w]
        out[name]=dict(n=len(cl),classes=len(np.unique(cl)),
            via_all=u.mean(0).tolist(),via_cap=v.mean(0).tolist(),
            delta=ci(delta[w]),equal_position=ci(100.*(full==cap)[w]),
            loss_vs_target_optimum=ci(gap[w]),
            count_no_hit=[int((z[:,2]>0).sum()) for z in (u,v)],
            recovered=int(((v[:,2]>0)&(u[:,2]==0)).sum()),
            lost=int(((u[:,2]>0)&(v[:,2]==0)).sum()))
    return out,delta


def run(j):
    start=time.monotonic()
    x,h,q,b,T,pi,files,gl,y,sha,prev=load_inputs(j)
    path=Path('oracle_text_rows_'+j+'.npz')
    meta=json.loads(Path('oracle_text_scores_'+j+'.json').read_text())
    assert checksum(path)==meta['cache']
    z=np.load(path)
    table=z['stats']
    sets=[pi,z['A'],z['B']]
    perm=[t.tensor(v,device='cuda') for v in sets]
    labels=[t.tensor(gl[v],device='cuda') for v in sets]
    check=[[],[],[]]
    vals=[]
    Y=t.tensor(y,device='cuda')
    # Reproduce the original matrix shapes to avoid changing tied scores.
    for i in range(0,len(x),64):
        sl=slice(i,i+64)
        s=t.cat([x[sl],q[sl,None]],1).flatten(0,1)@h.T
        yy=Y[sl].repeat_interleave(51)
        vals.append(t.stack([both(s.index_select(1,idx),lab,yy,c if i%2048==0 else None)
                        for idx,lab,c in zip(perm,labels,check)],1))
    ap=t.cat(vals).cpu().numpy()
    err=abs(ap[:,:,:,int(j)-1]-table[:,:,0,1:50,0]).max()
    assert err<1.e-8,err
    kd=[audit(c,l) for c,l in zip(check,labels)]
    res={}
    delta=[]
    for i in range(3):
        target=0 if not i else 3-i
        out,d=report(ap[:,i],table[:,target,1,1:50],y)
        res[str(i)]=out
        if i:delta.append(d)
        print(j,i,'all, cap, delta',out['all']['via_all'][0],out['all']['via_cap'][0],
              out['all']['delta'],out['unique']['delta'],flush=True)
    held=bootstrap(y)(np.mean(delta,0))
    save('oracle_text_cutoff',j,dict(inputs=sha,cache=meta['cache'],kd=kd,
        original_error=float(err),reports=res,held_all_minus_cap=held,seed=42,workers=6,
        bootstrap_by_class=10000,device=t.cuda.get_device_name(),seconds=time.monotonic()-start))


if __name__=='__main__':
    init()
    with t.inference_mode():
        for j in '12':run(j)
    print('DONE')
