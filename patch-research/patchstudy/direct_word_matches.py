"""Descriptive conditional pair tests. Labels only after P376 ranks are fixed."""
from direct_core import features,labels,post,init,save,t,np
from torch.nn.functional import normalize

KEYS=['mass','norm','cos','fp','tail','project','random','logits']


def pairs(s,L,Y):
    ix=s.argsort(dim=1,descending=True,stable=True)
    y=L[ix]==Y[:,None]
    cross=y[:,1:]!=y[:,:-1]
    idx=t.arange(len(L)-1,device=L.device).expand_as(cross)
    order=[]
    for key in (idx,(idx-199).abs()):
        left=key.masked_fill(~cross,len(L)).argsort(dim=1,stable=True)[:,:8]
        row=t.arange(len(s),device=L.device)[:,None]
        order.append(t.stack([ix[row,left],ix[row,left+1],y[row,left].long(),cross[row,left].long(),left+1],2))
    return t.stack(order,1)


def remove(x,y,u):
    unit=normalize(u)
    def resid(z):return z-unit*(z*unit).sum(1,keepdim=True)
    return (normalize(resid(x))*normalize(resid(y))).sum(1)


def measurements(F,H,Q,B,T,ix,wordperm,R):
    # For each sketch the compressed tensor holds two sets of eight photo pairs.
    shp=ix.shape[:3]
    ns=int(np.prod(shp))
    flat=ix[:,:,:,:2].reshape(-1)
    res=[]
    for i in range(0,2*ns,768):
        p=flat[i:i+768]
        q=t.arange(i,i+len(p),device=T.device)//(shp[1]*shp[2]*2)
        x,y=Q[q].double(),B[p].double()
        f,h=F[q].double(),H[p].double()
        a,b=post(x,T),post(y,T)
        w=a*b
        total=w.sum(1)
        mx,word=w.max(1)
        c=x@R
        d=y@R
        corr=(c*y).sum(1)/((c*x).sum(1)*(d*y).sum(1)).sqrt()
        z=t.stack([mx/total,b.norm(dim=1),(x*y).sum(1),(f*h).sum(1),total-mx,
             remove(f,h,T[word]),remove(f,h,T[wordperm[word]]),corr,word.double(),total],1)
        res.append(z)
    z=t.cat(res).reshape(*shp,2,-1)
    delta=z[:,:,:,0]-z[:,:,:,1]
    span=t.log(z[:,:,:,0,-1]/z[:,:,:,1,-1])
    assert span.min()>-1e-9
    return delta.cpu().numpy(),span.cpu().numpy()


def study(ix,d,span,y):
    out={}
    labels,c=np.unique(y,return_inverse=True)
    weights=np.random.default_rng(42).multinomial(len(labels),np.full(len(labels),1/len(labels)),10000)
    weights=np.vstack([np.ones(len(labels)),weights])
    for k,loc in enumerate(['first','near200']):
        win=ix[:,k,:,2]>0
        valid=ix[:,k,:,3]>0
        gap=span[:,k]
        same=d[:,k,:,-2]==0
        v=d[:,k,:,:len(KEYS)]
        for tag,filt in [('all',valid),('same',valid&same),('near',valid&(gap<=.01)),
                         ('same_near',valid&same&(gap<=.01))]:
            pc=[]
            counts=[]
            for side in (True,False):
                mask=filt&(win==side)
                score=(50+50*np.sign(v)*(1 if side else -1))*mask[:,:,None]
                sums=np.stack([np.bincount(c,weights=score[:,:,z].sum(1)) for z in range(len(KEYS))],1)
                n=np.bincount(c,weights=mask.sum(1))
                den=weights@n
                assert (den>0).all()
                pc.append((weights@sums)/den[:,None])
                counts.append(int(n.sum()))
            r=(pc[0]+pc[1])/2
            def ci(a):return [float(a[0]),*np.quantile(a[1:],[.025,.975]).tolist()]
            out[loc+'_'+tag]=dict(n=counts,sketches=int(filt.any(1).sum()),median_gap=float(np.median(gap[filt])),
               rank=float(np.median(ix[:,k,:,4][filt])),metrics={key:ci(r[:,i]) for i,key in enumerate(KEYS)},
               contrast={key:ci(r[:,a]-r[:,b]) for key,a,b in [('proj_random',5,6),('proj_fp',5,3),('fp_cos',3,2),('fp_logit',3,7)]})
    return out


@t.inference_mode()
def run(j):
    F,H,Q,B,U,V,hashes=features(j)
    names,L,Y,pi=labels(j)
    T=U.double()
    R=T-T.mean(0)
    R=R.T@R
    z=post(B.double(),T)
    perm=t.tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    selections=[]
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        s=post(Q[sl].double(),T)@z.T
        ix=pairs(s[:,pi],L,Y[sl])
        ix[:,:,:,:2]=pi[ix[:,:,:,:2]]
        selections.append(ix)
    del z
    idx=t.cat(selections)
    d,gap=measurements(F,H,Q,B,T,idx,perm,R)
    ans=study(idx.cpu().numpy(),d,gap,Y.cpu().numpy())
    for k,v in ans.items():
        print(j,k,v['n'],v['sketches'],round(v['median_gap'],5),[round(a[0],2) for a in v['metrics'].values()])
    save('direct_word_matches',j,dict(data=ans,inputs=hashes,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
