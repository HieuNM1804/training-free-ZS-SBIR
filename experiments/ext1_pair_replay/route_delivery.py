"""Does a spatial preference reversal transfer through the unchanged nonlinear CLS readout?"""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def byclass(y,rows):
    return np.stack([np.bincount(y,v.astype(float),minlength=25) for v in rows],1)

def audit(T,mu,X,tab,lab,ap=None):
    w=tab[:,3];a,b=w[:,:2].astype(int).T
    h=w[:,2];Y=w[:,3];opp=w[:,6]<0
    assert h.min()>=0
    first=[];adv=[];adjust=.5*mu.log();err=0.
    for i in range(0,len(X),128):
        sl=slice(i,i+128);V=X[sl,:,:].cuda()
        L=100*(V.flatten(0,1)@T.T)+adjust
        L=L.view(len(V),V.size(1),-1)
        def take(arr):
            return L.gather(2,torch.as_tensor(arr[sl],device='cuda')[:,None,None].expand(-1,L.size(1),-1)).squeeze(-1)
        gap=take(a)-take(b)
        first.append(L.argmax(2).cpu().numpy());adv.append(gap.cpu().numpy())
    gap=np.concatenate(adv);top=np.concatenate(first)
    err=abs(gap[:,0]-h).max()
    assert err<1.e-4
    assert (gap[:,0]>=-1.e-4).all()
    print('replay',len(w),float(err),sum(top[:,0]!=a),flush=True)
    views=[]
    for j in (1,2):
        x=gap[:,j];lower=x<h;change=x<0
        masks=np.stack([~opp,opp&~change&~lower,opp&~change&lower,opp&change&(Y>=0),opp&change&(Y<0)])
        assert (masks.sum(0)==1).all()
        base=[np.ones(len(w)),opp,opp*lower,opp*change,opp*(top[:,j]==b),(top[:,j]!=a),
              opp*h,opp*x,opp*Y,opp*change*Y,opp*change*(Y<0),opp*(Y<0),opp*change*(top[:,j]!=b)]
        views.append(byclass(lab,base))
    out={'stats':np.stack(views),'err':np.array([err,sum(top[:,0]!=a)])}
    if ap is not None:
        ref=ap['NN'][:,0].astype(float)
        for j,tag in [(1,'PN'),(1,'PP'),(2,'FF')]:
            x=gap[:,j];lower=x<h;change=x<0
            masks=np.stack([~opp,opp&~change&~lower,opp&~change&lower,opp&change&(Y>=0),opp&change&(Y<0)])
            gain=ap[tag][:,0].astype(float)-ref
            groups=[]
            for mask in masks:
                groups.append(byclass(lab,[mask,mask*ref,mask*gain,mask*gain.clip(min=0),mask*(-gain).clip(min=0),mask*Y]))
            out[tag]=np.stack(groups)
    return out

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,m=rm.bank(c)
    refs={}
    for k,fn,h in [('features',io.META/'ordered_spatial.pt','ae6d6f423243cdfb43c87cfa976b300fc984c8f9c40aaa0ae704e1cf77239351'),
        ('queries',io.OUT/'ordered_spatial_queries.npz','f533b5cdd4e6f65199007b27ec109b6f95839ecb09777f89a8a08a14dc9089b5'),
        ('details',io.OUT/'route_reversal_details.npz','ae6f719aabfc12794c5806c33767c7440d89bf060c0808c777552f17fa53319c')]:
        refs[k]=io.sha(fn);assert refs[k]==h
    tab=np.load(io.OUT/'route_reversal_details.npz')
    ap=np.load(io.OUT/'ordered_spatial_queries.npz')
    data=torch.load(io.META/'ordered_spatial.pt',weights_only=True,map_location='cpu',mmap=True)['rows']
    g=r['g'];y=g[r['s']]
    q=audit(T[0],m,data['q'],tab['q'],y,ap)
    v=audit(T[1],m,data['g'],tab['g'],g)
    print(q['stats'].sum(1),v['stats'].sum(1),flush=True)
    np.savez_compressed(io.OUT/'route_delivery.npz',**refs,**q,gstats=v['stats'],gerr=v['err'],
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
