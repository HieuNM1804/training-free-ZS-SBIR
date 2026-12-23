"""Test which readout wins when it reverses the two top text coordinates."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,route_transfer as rt

def compare(X,V,T,mu,target):
    parts=[]
    for i in range(0,len(X),128):
        sl=slice(i,i+128)
        L=100*(X[sl]@T[0].T);prior=mu.log()*.5
        rows=[]
        for k,(start,end) in enumerate([(0,601),(601,len(mu)),(0,len(mu)),(0,len(mu))]):
            A=L if k<3 else L+prior
            a,b=A[:,start:end].topk(2,dim=1).indices.T+start
            gap=A.gather(1,a[:,None])-A.gather(1,b[:,None])
            y=100*(target[sl]*(T[1,a].double()-T[1,b].double())).sum(1,keepdim=True)
            shift=100*(V[sl]*(T[0,a].double()-T[0,b].double())[:,None,:]).sum(2)
            if k==3:shift+=(prior[a]-prior[b])[:,None]
            rows.append(torch.cat([a[:,None],b[:,None],gap,y,shift],1))
        parts.append(torch.stack(rows,1).cpu())
    return torch.cat(parts).numpy()

def query_ap(Q,G,g,s,options):
    out=[];den=torch.arange(1,len(g)+1,device=g.device,dtype=torch.double)
    y=g[s];G=G.double()
    for i in range(0,len(Q),128):
        sl=slice(i,i+128);v=Q[sl].double()@G.T
        ok=g==y[sl,None]
        def ap(z):
            order=z.argsort(1,descending=True)
            hit=ok.gather(1,order)
            return ((hit.cumsum(1)/den)*hit).sum(1)/hit.sum(1)
        base=ap(v)
        pair=torch.as_tensor(options[sl,:,:2],device=g.device,dtype=torch.long)
        a,b=pair[:,3,:].T
        val=Q[sl].double().gather(1,pair[:,3,:])
        assert (val[:,0]>=val[:,1]-1.e-6).all()
        c=(val[:,0:1]-val[:,1:2])*(G.T[b]-G.T[a])
        tmp=[base,ap(v+.5*c),ap(v+c),ap(v-val[:,1:2]*G.T[b])]
        for j in range(4):
            u=pair[:,j,0];q=Q[sl].double().gather(1,u[:,None])
            tmp.append(ap(v-q*G.T[u]))
        out.append(torch.stack(tmp,1).cpu())
        if i%4096==0:print('order',i,flush=True)
    return torch.cat(out).numpy()

def match(code,gap,flip):
    ans=np.full(len(code),-1,dtype=int)
    idx=np.lexsort((gap,code))
    for group in np.split(idx,np.where(np.diff(code[idx]))[0]+1):
        a=group[flip[group]];b=group[~flip[group]]
        if not len(a) or not len(b):continue
        j=np.searchsorted(gap[b],gap[a])
        left=b[np.maximum(j-1,0)];right=b[np.minimum(j,len(b)-1)]
        ans[a]=np.where(abs(gap[left]-gap[a])<=abs(gap[right]-gap[a]),left,right)
    take=ans>=0
    assert (code[take]==code[ans[take]]).all() and flip[take].all() and not flip[ans[take]].any()
    return ans

def sum_by(y,columns):
    return np.stack([np.bincount(y,v,minlength=25) for v in columns],1)

def totals(x,y,source,ap=None):
    rows=[]
    for k,tab in enumerate(x.transpose(1,0,2)):
        a,b,h,Y=tab[:,:4].T
        code=a.astype(np.int64)*33121+b.astype(np.int64)
        close=h<=np.median(h)
        heads=[]
        for plane in tab[:,4:].T:
            flip=plane<0
            fields=[np.ones(len(y)),Y,Y<0,close,flip,flip*Y,flip*(Y<0),flip*h,flip*close,flip*close*Y,flip*close*(Y<0)]
            if ap is not None:
                base=ap[:,0];dw=ap[:,4+k]-base
                fields.extend([dw*flip,dw.clip(min=0)*flip])
            if k==3 and ap is not None:
                fields.extend([(ap[:,j]-base)*flip for j in range(1,4)])
            else:fields.extend([np.zeros(len(y))]*3)
            for label in [y,source]:
                ix=match(code*20000+label,h,flip)
                valid=ix>=0
                fields.extend([valid,(Y-Y[ix])*valid,abs(h-h[ix])*valid])
                if ap is not None:
                    fields.extend([(dw-dw[ix])*valid,(base-base[ix])*valid])
            heads.append(sum_by(y,fields))
        rows.append(np.stack(heads))
    return np.stack(rows)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,mu=rm.bank(c)
    (V,W),err=rt.visual(c)
    X=c['q'].cuda();Z=c['g'].cuda()
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    y=g[s];ix=torch.arange(len(g),device='cuda')
    A=compare(X,V,T,mu,rt.targets(Z,g,ix,y,s))
    B=compare(Z,W,T.flip(0),mu,rt.targets(X,y,s,g,ix))
    Q=rm.embed(X,T[0],mu,False);G=rm.embed(Z,T[1],mu,False)
    ap=query_ap(Q,G,g,s,A)
    print('AP',ap.mean(0),flush=True)
    tmp=io.OUT/'route_reversal_details.npz'
    np.savez_compressed(tmp,q=A,g=B,ap=ap)
    sy=y.cpu().numpy()
    q=totals(A,sy,r['s'],ap);b=totals(B,r['g'],np.arange(len(g)))
    best=np.maximum(ap[:,:3].max(1),ap[:,[3,7]].max(1))
    base=ap[:,0]
    term=sum_by(sy,[base,*[ap[:,j]-base for j in range(1,8)],(ap[:,1]-base).clip(min=0),best-base])
    print('totals',q.shape,b.shape,term.sum(0)/len(y),flush=True)
    np.savez_compressed(io.OUT/'route_reversal.npz',q=q,g=b,term=term,details=io.sha(tmp),err=err,
        ref=io.sha(io.OUT/'native_support.npz'),code=io.sha(__file__),rt=io.sha(rt.__file__),
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
