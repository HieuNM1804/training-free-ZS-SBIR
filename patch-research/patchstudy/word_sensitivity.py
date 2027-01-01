"""Word sensitivity under an isotropic final visual LayerNorm state. Diagnostic only."""
from direct_core import features,labels,post,evaluate,verified,init,save,t,np
from direct_word_matches import pairs
from gallery import load
from ce_bank import IDBITS,IDSHA
import hashlib,base64


def bank(v):
    sha=verified(('t_ce.npy','ce_language'))
    T=t.tensor(np.load('t_ce.npy'),device='cuda',dtype=t.float64)
    R=T-T.mean(0)
    A=v.ln_post.weight.double()[:,None]*v.proj.double()
    A=A-A.mean(0)
    b=v.ln_post.bias.double()@v.proj.double()
    d=len(A)
    # cov(z) = d/(d-1) (I - 11'/d), A already centered
    cov=A.T@A*d/(d-1)
    D=(cov.trace()+b@b).sqrt()
    def variance(r):return ((90/D)**2)*(r@cov*r).sum(1)
    var=variance(R)
    mean=(90/D)*(R@b)
    direct=(90/D)**2*(d/(d-1))*(R@A.T).square().sum(1)
    err=(direct-var).abs().max().item()
    assert err<1e-10
    n2=R.square().sum(1)
    rng=t.Generator(device=T.device).manual_seed(42)
    rot=t.linalg.qr(t.randn((512,512),dtype=T.dtype,device=T.device,generator=rng)).Q
    p=t.tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    table=dict(variance=var,length=n2,unit=var/n2,rotation=variance(R@rot),
               mean=mean,logmoment=mean+var*.5,perm=var[p])
    info=dict(bank=sha,denom=float(D),error=err,projection=float(A.mean(0).abs().max()),
              keys=list(table),quantiles={k:t.quantile(x,t.tensor([.01,.5,.99],device=T.device,dtype=T.dtype)).tolist() for k,x in table.items()})
    ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
    assert hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA
    return t.stack(list(table.values()),1),info,ids


def study(ix,word,gap,y,info,ids,table):
    # predictions positive if the earlier member has a LOWER statistic
    out={}
    classes,cl=np.unique(y,return_inverse=True)
    weights=np.random.default_rng(42).multinomial(len(classes),np.ones(len(classes))/len(classes),10000)
    w=np.vstack([np.ones(len(classes)),weights])
    for i,label in enumerate(('first','near200')):
        left=ix[:,i,:,2].astype(bool)
        crossing=ix[:,i,:,3].astype(bool)
        a,b=word[:,i].transpose(2,0,1)
        distinct=a!=b
        vote=50+50*np.sign(table[b]-table[a])*np.where(left,1,-1)[:,:,None]
        for tag,mask in [('all',crossing&distinct),('near',crossing&distinct&(gap[:,i]<=.01))]:
            samples=[]
            query=[]
            n=[]
            for side in (True,False):
                ok=mask&(left==side)
                cnt=ok.sum(1)
                votes=(vote*ok[:,:,None]).sum(1)
                def average(row,den):
                    counts=np.bincount(cl,weights=den)
                    sums=np.stack([np.bincount(cl,weights=x) for x in row.T],1)
                    assert (w@counts>0).all()
                    return (w@sums)/(w@counts)[:,None]
                samples.append(average(votes,cnt))
                query.append(average(votes/cnt.clip(min=1)[:,None],cnt>0))
                n.append([int(ok.sum()),int((cnt>0).sum())])
            def ci(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
            score=sum(samples)/2
            q=sum(query)/2
            def results(x):return {k:ci(x[:,r]) for r,k in enumerate(info['keys'])}
            good=np.where(left,a,b)[mask]
            bad=np.where(left,b,a)[mask]
            def top(xx,yy):
                v,h=[np.bincount(x,minlength=len(ids)) for x in [xx,yy]]
                return [[int(ids[k]),int(v[k]),int(h[k]),float(table[k,0])] for k in (-v).argsort()[:12]]
            out[label+'_'+tag]=dict(n=n,valid=int(crossing.sum()),different=int((crossing&distinct).sum()),
                  per_boundary=results(score),per_query_side=results(q),
                  margin={k:ci(score[:,0]-score[:,r]) for r,k in enumerate(info['keys']) if r},
                  frequent_right=top(good,bad),frequent_wrong=top(bad,good))
    return out


@t.inference_mode()
def run(j,table,info,ids):
    F,H,Q,B,U,V,hashes=features(j)
    assert hashes['t_ce.npy']==info['bank']
    names,L,Y,pi=labels(j)
    T=U.double()
    P=post(B.double(),T)
    found=[]
    ref=[]
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        s=post(Q[sl].double(),T)@P.T
        ref.append(evaluate(s[:,pi],L,Y[sl],j))
        ix=pairs(s[:,pi],L,Y[sl])
        ix[:,:,:,:2]=pi[ix[:,:,:,:2]]
        found.append(ix)
    ix=t.cat(found)
    best=[]
    lg=[]
    for i in range(0,len(Y),64):
        idx=ix[i:i+64,:,:,:2]
        p=post(Q[i:i+64].double(),T)
        joint=p[:,None,None,None,:]*P[idx]
        best.append(joint.argmax(-1))
        ls=joint.sum(-1).log()
        lg.append(ls[...,0]-ls[...,1])
    gap=t.cat(lg)
    assert float(gap.min())>=-1e-10
    result=study(ix.cpu().numpy(),t.cat(best).cpu().numpy(),gap.cpu().numpy(),
        Y.cpu().numpy(),info,ids,table.cpu().numpy())
    for k,d in result.items():print(j,k,d['n'],{x:round(v[0],2) for x,v in d['per_boundary'].items()})
    save('word_sensitivity',j,dict(inputs=hashes,model=info,study=result,
         p376=t.cat(ref).double().mean(0).tolist(),device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        values,info,ids=bank(load())
        print(info)
        for j in '12':run(j,values,info,ids)
    print('DONE')
