"""Independent proposal ceilings with post-hoc label access only after score construction."""
from direct_core import init,save,verified,t,np,features,post,interval,labels
from gallery import paths,load
from open_encode import Interior,cv2
from fill_choice_encode import visual,altered,Images
from proposal_bounds import envelope,prefix,small,nominate,literal,CASES,K
from error_triad import tags
from ranking_depth import measure
from direct_verify import replay
import time

BASES=('p376','two')


def check(j,v,T,Q,Z,P,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def both(x,z,p):
        a=post(x.double(),T)
        b=(a+post(z.double(),T))*.5
        return t.stack([row for w in [a,b] for row in envelope(w,p).values()],1)
    def fn(iq,ig):
        sk=Interior([q[i] for i in iq])
        raw,a,_=[t.stack(b).cuda() for b in zip(*(sk[i] for i in range(len(iq))))]
        x=visual(v,raw)[1]
        z=altered(v,raw,a)[1]
        no=((raw.amin(-1)==255)*a).flatten(1).sum(1)==0
        z[no]=x[no]
        files=Images([g[i] for i in ig])
        p=post(visual(v,t.stack([files[i] for i in range(len(ig))]).cuda())[2].double(),T)
        return both(x,z,p)
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    r=both(Q[iq],Z[iq],P)
    high=r.argmax(2).flatten().tolist()
    a=t.stack([fn([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    b=fn(iq,ig)
    c=fn(iq[::-1]+iq[:2],high+ig[::-1]+ig)
    d=fn(iq,high+ig)
    e=fn(iq+iq[::-1],ig)
    offset=len(high)
    err=[a-b.diagonal(dim1=0,dim2=2).T,b-r[:,:,ig],b-c[:n,:,offset:offset+n].flip([0,2]),
         b-c[:n,:,offset+n:].flip(0),b[:2]-c[n:,:,offset+n:],b-d[:,:,offset:],
         d-r[:,:,high+ig],b-e[:n],b-e[n:].flip(0)]
    mx=t.stack([a0.abs().flatten().max() for a0 in err]).max().item()
    assert mx<2e-4
    return dict(n=n,max_abs=mx,higher=(r.max(2).values>r[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
         literal=max(literal(w,P[:15]) for w in (post(Q[:11].double(),T),post(Z[:11].double(),T))))


def endpoint(lo,hi,L,Y,j):
    is_pos=L[None]==Y[:,None]
    top=t.where(is_pos,hi,lo)
    best,_=measure(top,L,Y,False)
    if j=='1':return best,best[:,0]
    bottom=t.where(is_pos,lo,hi)
    h=bottom.argsort(dim=1,descending=True,stable=True)[:,:200]
    low=(L[h]==Y[:,None]).sum(1)
    ix=top.argsort(dim=1,descending=True,stable=True)[:,:200]
    opt=L[ix]==Y[:,None]
    assert (low<=opt.sum(1)).all()
    bound=prefix(opt,low,200).cpu()
    assert (best[:,1]<=bound+1.e-7).all()
    return best,bound


def oracle_name(q,p,lo,ids,y,pt,pi):
    valid=ids[y]>=0
    a=ids[y].clamp_min(0)
    qy=q.gather(1,a[:,None])
    cap=q.topk(32,dim=1).values[:,-1:]
    py=p.T[a]
    ok=(py>=pt[None])&(qy<cap)&valid[:,None]
    return dict(cap=lo+((cap-qy)*py*ok)[:,pi],open=lo+((q.amax(1,keepdim=True)-qy)*py*ok)[:,pi])


@t.inference_mode()
def run(v,j,grid):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    ck=check(j,v,T,Q,Z,P)
    print('checks',j,ck)
    packed=nominate(P)
    names,L,Y,pi=labels(j)
    ranks={}
    rows={}
    # Calculate all direct scores and endpoints before reading the evaluation vocabulary.
    buf={k:t.empty(len(Y),len(L),device=T.device,dtype=t.double) for src in BASES for k in [src,*[src+'_'+b for b in CASES]]}
    for i in range(0,len(Y),192):
        sl=slice(i,i+192)
        x=post(Q[sl].double(),T)
        for k,w in zip(BASES,[x,(x+post(Z[sl].double(),T))*.5]):
            for tag,s in envelope(w,P,packed).items():
                buf[k if tag=='base' else k+'_'+tag][sl]=s[:,pi]
        if i%3840==0:print('forming',j,i,round(time.monotonic()-start,2))
    print('frozen',j)
    ids,hashes['eval_mapping']=tags(names,T.device)
    col=int(j)-1
    bounds={}
    for i in range(0,len(Y),256):
        sl=slice(i,i+256)
        d={k:s[sl] for k,s in buf.items()}
        d['fp']=(F[sl]@H.T)[:,pi]
        for k,s in d.items():
            a,r=measure(s,L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Y),len(L),dtype=t.float32)
            ranks[k][sl]=r
            rows.setdefault(k,[]).append(a)
        x=post(Q[sl].double(),T)
        for k,w in zip(BASES,[x,(x+post(Z[sl].double(),T))*.5]):
            orig=d[k]
            true=oracle_name(w,P,orig,ids,Y[sl],packed[0][:,-1],pi)
            for tag in CASES:
                key=k+'_'+tag
                best,cap=endpoint(orig,d[key],L,Y[sl],j)
                rows.setdefault(key+'_optim',[]).append(best)
                bounds.setdefault(key,[]).append(cap)
                if tag in true:
                    assert (true[tag]<=d[key]+1e-13).all()
                    a,_=measure(true[tag],L,Y[sl],False)
                    assert (a[:,col]<=cap+1e-7).all()
                    rows.setdefault(key+'_name',[]).append(a)
                for ctrl in [k,key]:
                    assert (rows[ctrl][-1][:,col]<=cap+1e-7).all()
    del buf
    rows={k:t.cat(a) for k,a in rows.items()}
    y=Y.cpu().numpy()
    ap={k:v[:,col].numpy() for k,v in rows.items()}
    heights={k:t.cat(a).numpy() for k,a in bounds.items()}
    out={}
    for k,u in heights.items():
        src=k.split('_')[0]
        relevant=[src,'two',k,k+'_optim',k+'_name']
        out[k]=dict(mean=interval(u,y),delta={a:interval(u-ap[a],y) for a in relevant if a in ap},
            vs_base={a:interval(ap[a]-ap[src],y) for a in relevant if a in ap})
    metrics={k:v.mean(0)[[col,col+2,4,5,11]].tolist() for k,v in rows.items()}
    print(j,{k:round(v['mean'][0],3) for k,v in out.items()})
    print(j,{k:round(v[0],3) for k,v in metrics.items() if 'optim' not in k})
    kd=replay(j,rows,ranks,L,Y)
    save('proposal_grade',j,dict(kd=kd,check=ck,metrics=metrics,upper=out,grid=grid,workers=9,
        inputs=hashes,seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    grid=small()
    print('exhaustive test',grid)
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(v,j,grid)
    print('DONE')
