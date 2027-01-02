"""Use a distinct photo head to score each selection on all images. No test-time views."""
from heldout_encode import read,tokens,t,np,paths,Images,time,verified
from transfer_control import sources,pair_control
from direct_ablation import main,grade,record,earlier,deltas
from direct_core import interval


KEYS=('fp','max_patch','self','in_sample','heldout')


def block(x,p,h,audit=False):
    n,b=len(x),len(h)
    # The positive scale of the 11-head descriptor does not change its winning token.
    a=(x.flatten(0,1)@p.flatten(0,1).T).view(n,50,b,12)
    sim=(x.flatten(0,1)@h.T).view(n,50,b)
    train=a.neg().add_(sim.unsqueeze(3))
    pred,ids=train.max(1)
    test=a.gather(1,ids[:,None]).squeeze(1)
    if audit:
        assert (a.sum(3)-sim).abs().max()<2.e-5
        direct=t.einsum('ntc,bhc->ntbh',x[:4],h[:5,None]-p[:5])
        assert (direct-train[:4,:,:5]).abs().max()<2.e-5
        assert (test+pred-sim.gather(1,ids.transpose(1,2)).transpose(1,2)).abs().max()<2.e-5
        assert (train[:,0].sum(2)/11-sim[:,0]).abs().max()<2.e-5
    return dict(fp=sim[:,0],max_patch=sim[:,1:].amax(1),self=sim.amax(1),
                in_sample=pred.sum(2)/11,heldout=test.sum(2))


def exhaustive(x,p,h):
    start=time.monotonic()
    d={k:t.empty(len(x),len(h),device=x.device) for k in KEYS}
    for i in range(0,len(x),128):
        for z in range(0,len(h),2048):
            region=slice(z,z+2048)
            tmp=block(x[i:i+128],p[region],h[region],not (i or z))
            for k in KEYS:d[k][i:i+128,region]=tmp[k]
        if i%3072==0 or i+128>=len(x):
            t.cuda.synchronize()
            print('full gallery',min(i+128,len(x)),len(x),round(time.monotonic()-start,1),flush=True)
    fp=x[:,0].contiguous()@h.T
    assert (d['fp']-fp).abs().max()<2.e-5
    d['fp']=fp
    assert all(t.isfinite(v).all() for v in d.values())
    return d


def verify(j,m,ref,n=8):
    _,g,_,s,_=paths('sketchy_'+j)
    def encode(ds,idx):
        z=Images([ds[i] for i in idx])
        return t.stack([z[i] for i in range(len(idx))]).cuda()
    def calc(iq,ig):
        return t.stack(list(block(tokens(m,encode(s,iq)),*read(m,encode(g,ig))).values()),1)
    iq=np.linspace(0,len(s)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    v=t.stack([r[iq] for r in ref.values()],1)
    high=v.argmax(2).flatten().tolist()
    k=len(high)
    a=t.stack([calc([i],[h])[0,:,0] for i,h in zip(iq,ig)])
    pair=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[a-pair.diagonal(dim1=0,dim2=2).T,pair-v[:,:,ig],pair-c[:n,:,k:k+n].flip([0,2]),
            pair-c[:n,:,k+n:].flip(0),pair[:3]-c[n:,:,k+n:],pair-d[:,:,k:],d-v[:,:,high+ig],
            pair-e[n:],pair-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    print("pixel",mx.tolist(),flush=True)
    assert float(mx.max())<2.e-4,mx
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),higher=(v.amax(2)>v[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
                pairs=n,tol=2.e-4)


def controls(j,x,h,s,prior):
    _,files,gl,qs,y=paths('sketchy_'+j)
    gl=gl.numpy()
    src,loc,wrong,_=sources(files,qs,gl,y.numpy())
    # Only FP rows are needed in the pair_control pairing rule.
    ids,gap,_,_=pair_control(t.cat([x[:,:1],h[src,None]]),loc,wrong,gl[src])
    ok=gap<=.001
    r=t.where(ok)[0]
    pos=t.tensor(src,device=x.device)[ids['same'][r]-len(qs)]
    neg=t.tensor(src,device=x.device)[ids['matched'][r]-len(qs)]
    sub=loc[r.cpu().numpy()]
    c,cnt=np.unique(sub,return_counts=True)
    labels=gl[src[c]]
    assert len(r)==prior['diagnostic_only']['all']['matched']['queries']
    def report(z):
        total=np.bincount(sub,weights=z.double().cpu().numpy(),minlength=len(src))
        return interval(total[c]/cnt,labels)
    d={}
    for k,v in s.items():
        a,b=v[r,pos],v[r,neg]
        d[k]=dict(win_pct=report(50+50*(a-b).sign()),difference=report(a-b),
            same_class_gain=report(a-s['fp'][r,pos]),other_class_gain=report(b-s['fp'][r,neg]))
    u=x[r,1:]
    i=(u@h[pos,:,None]).squeeze(2).argmax(1)
    l=(u@h[neg,:,None]).squeeze(2).argmax(1)
    # How often do the two candidates select the same location?
    return dict(n=len(r),sources=len(c),same_position_pct=report(100.*(i==l)),metrics=d)


def run(j,m):
    start=time.monotonic()
    sha={}
    enc=earlier(j,sha,'heldout_encode')
    prev=earlier(j,sha,'reciprocal_grade')
    prior=earlier(j,sha,'transfer_control')
    def get(name,log,match):
        f=name+j+'.npy'
        sha[f]=verified((f,log))
        assert sha[f]==match
        a=np.load(f)
        return t.tensor(a.T.copy() if name=='photo' else a,device='cuda')
    x=get('ce_tokens','ce_tokens',prev['inputs']['ce_tokens'+j+'.npy'])
    h=get('photo','gallery_fp',prev['inputs']['photo'+j+'.npy'])
    p=get('heldout','heldout_encode',enc['sha'])
    assert (p.sum(1)-h).abs().max()<2.e-5
    s=exhaustive(x,p,h)
    ck=verify(j,m,s)
    diag=controls(j,x,h,s,prior)
    print('matched',j,{k:a['win_pct'][0] for k,a in diag['metrics'].items()},flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    del s
    assert abs(np.subtract(metrics['fp'],prev['metrics']['fp'])).max()<1.e-7
    y=Y.cpu().numpy()
    fp={k:deltas(maps[k]-maps['fp'],y) for k in KEYS[1:]}
    comp={k:deltas(maps['heldout']-maps[k],y) for k in KEYS[1:-1]}
    oracle=interval(np.maximum(maps['heldout'][:,0]-maps['fp'][:,0],0),y)
    print(j,'paired',fp['heldout'][0],'oracle',oracle,flush=True)
    record('heldout_grade',j,sha,ck,metrics,rows,ranks,L,Y,start,vs_fp=fp,vs_control=comp,
           diagnostic_only=diag,oracle_delta_fp_or_heldout_only=oracle,bootstrap_by_class=10000,encode_workers=10)


if __name__=='__main__':main(run)
