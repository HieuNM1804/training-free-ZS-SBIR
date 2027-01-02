"""Single-image diagnosis. Only the evaluator below uses the winning swap or AP changes."""
from coalition_encode import alternatives,shuffle_table,tokens,Images,paths
from fp_reflection import patch_ap,ratio_interval
from direct_core import t,np,interval,verified
from direct_ablation import main,earlier,grade,deltas,record
from pathlib import Path
import time

KEYS=('fp','peer','shuffled','ends')


def verify(j,m,c,p,H,s,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def get(fs,i):
        ds=Images([fs[k] for k in i])
        return t.stack([ds[k] for k in range(len(i))]).cuda()
    def calc(iq,ig):
        z,i=alternatives(m,get(q,iq))[:2]
        h=tokens(m,get(g,ig))[:,0]
        r=t.arange(len(i),device=i.device)
        return z[r[:,None],i]@h.T,i,z
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=t.stack([s[k][iq] for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    alone=[calc([a],[b]) for a,b in zip(iq,ig)]
    a=t.cat([z[0] for z in alone])[:,:,0]
    b,ib,vec=calc(iq,ig)
    d,id_,_=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    e,ie,_=calc(iq,high+ig)
    f,if_,_=calc(iq[::-1]+iq,ig)
    assert all(t.equal(w,ib) for w in (p[iq],t.cat([z[1] for z in alone]),id_[:n].flip(0),ie,if_[n:]))
    errs=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-d[:n,:,k:k+n].flip([0,2]),b-d[:n,:,k+n:].flip(0),
          b[:3]-d[n:,:,k+n:],b-e[:,:,k:],e-ref[:,:,high+ig],b-f[n:],b-f[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errs]).amax(0)
    err=float((vec-c[iq]).abs().max())
    assert max(err,float(mx.max()))<2.e-4
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2.e-4,all_choices_identical=True,max_49=err,
      higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def diagnose(ap,p,peer,ends,mass,fp,y):
    n=len(y)
    r=np.arange(n)
    src=p[:,0]
    valid=np.arange(49)[None]!=src[:,None]
    d=ap-fp[:,None]
    d[abs(d)<1.e-9]=0
    best=ap.argmax(1)
    gain=ap.max(1)-fp
    assert gain.min()>-1.e-7
    def ci(x):return interval(x,y)
    oracle=dict(ap=ci(ap.max(1)),gain=ci(gain),possible_gain5=ci((gain>=5)*100.),
        always_worse=ci(100.*(np.where(valid,d,-np.inf).max(1)<0)),mean_swap=ci(np.where(valid,d,0).sum(1)/48),
        share_improving=ci(100*((d>0)&valid).sum(1)/48),median_gain=float(np.median(gain)))
    def stats(mask):
        if not mask.any():return {}
        return dict(n=int(mask.sum()),gain=interval(gain[mask],y[mask]),
            ap=interval(ap.max(1)[mask],y[mask]),fp=interval(fp[mask],y[mask]),
            share5=interval(100.*(gain[mask]>=5),y[mask]))
    oracle['by_fp']={k:stats(mask) for k,mask in
        [('zero',fp==0),('low',fp<50),('middle',(fp>=50)&(fp<90)),('high',fp>=90)]}
    methods={}
    for i,k in enumerate(KEYS[1:],1):
        ix=p[:,i]
        changed=ix!=src
        dx=d[r,ix]
        methods[k]=dict(changed=ci(changed*100.),gain=ci(np.maximum(dx,0)),loss=ci(np.maximum(-dx,0)),
                     help5=ci(100.*(dx>=5)),hurt5=ci(100.*(dx<=-5)),exact_best=ci(100.*(ap[r,ix]==ap.max(1))))
    perm=shuffle_table('cpu').numpy()[src]
    pred={'peer':peer,'ends':ends,'shuffled':np.take_along_axis(peer,perm,axis=1)}
    def accuracy(v):
        # Directional accuracy. A tie gives half a vote and true ties are excluded.
        out={}
        for key,sign in [('improve',1),('hurt',-1)]:
            ok=(sign*d>0)&valid
            out[key]=ratio_interval((ok*(50.+50.*sign*np.sign(v))).sum(1),ok.sum(1),y)
        out['balanced_mean']=(out['improve'][0]+out['hurt'][0])/2
        return out
    relation={k:accuracy(v) for k,v in pred.items()}
    return dict(oracle=oracle,decisions=methods,relation=relation,
            heaviest_share=ci(mass[r,src]*100./12),winning_destination_share=ci(mass[r,best]*100./12))


def run(j,m):
    start=time.monotonic()
    files={'coalition'+j+'.npz':'coalition_encode','photo'+j+'.npy':'gallery_fp','ce_tokens'+j+'.npy':'ce_tokens'}
    sha={k:verified((k,v)) for k,v in files.items()}
    enc=earlier(j,sha,'coalition_encode')
    prev=earlier(j,sha,'fp_maximum_bound')
    other=earlier(j,sha,'canvas_span')
    assert sha['coalition'+j+'.npz']==enc['sha']
    z=np.load('coalition'+j+'.npz')
    c=t.tensor(z['codes'],device='cuda')
    p=t.tensor(z['picks'],device='cuda')
    H=t.tensor(np.load('photo'+j+'.npy').T.copy(),device='cuda')
    fp=t.tensor(np.load('ce_tokens'+j+'.npy',mmap_mode='c')[:,0],device='cuda')
    r=t.arange(len(p),device=p.device)
    assert float((c[r,p[:,0]]-fp).abs().max())<2.e-4
    # The unchanged column is exactly the reference FP, including any ties.
    c[r,p[:,0]]=fp
    s={k:c[r,p[:,i]]@H.T for i,k in enumerate(KEYS)}
    ck=verify(j,m,c,p,H,s)
    print(j,'locked',ck,flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    assert abs(np.subtract(metrics['fp'],prev['metrics']['fp'])).max()<1.e-7
    ck['vs_batched_original']=np.subtract(metrics['fp'],other['metrics']['fp_raw']).tolist()
    y=Y.cpu().numpy()
    contrasts={a+'_vs_'+b:deltas(maps[a]-maps[b],y) for a,b in
              [('peer','fp'),('peer','shuffled'),('peer','ends'),('shuffled','fp'),('ends','fp')]}
    print(j,'vs FP',contrasts['peer_vs_fp'][0],flush=True)
    pi=t.tensor(np.random.default_rng(42).permutation(len(H)),device=H.device)
    ap,kd=patch_ap(j,t.cat([fp[:,None],c],1),H,L,Y,pi)
    dif={k:float(abs(ap[r,p[:,i]].cpu().numpy()-maps[k][:,0]).max()) for i,k in enumerate(KEYS)}
    print(j,'audit',dif,flush=True)
    mean_err={k:float(abs(ap[r,p[:,i]].cpu().numpy()-maps[k][:,0]).mean()) for i,k in enumerate(KEYS)}
    assert max(mean_err.values())<.001
    for i,k in enumerate(KEYS):
        ap[r,p[:,i]]=t.tensor(maps[k][:,0],device=p.device)
    audit=diagnose(ap.cpu().numpy(),z['picks'],z['peer'],z['ends'],z['mass'],maps['fp'][:,0],y)
    print(j,'oracle',audit['oracle']['gain'],'vote',audit['relation']['peer'],flush=True)
    record('coalition_grade',j,sha,ck,metrics,rows,ranks,L,Y,start,controls=contrasts,diagnostic_only=audit,
           verification_49=kd,max_error=dif,mean_error=mean_err,encode_workers=enc['workers'])


if __name__=='__main__':main(run)
