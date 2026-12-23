"""Check the AP prefix reconstruction and count the conflict without reconstructing."""
from .role_tailmass_report import np,d,rows,summary
from .role_b1shape_report import read

def report():
    import torch
    torch.set_num_threads(1);rng=np.random.default_rng(42)
    # Toy scores. Same float representation, no CLIP model or dataset inputs.
    for ties in [False,True]:
        a=rng.random((32,17100)).astype(np.float32) if ties else np.tile(np.arange(17100,dtype=np.float32),(32,1))
        if ties:a=np.round(a,2)
        x=torch.from_numpy(a);p=x.topk(200,dim=1).indices.numpy();q=x.topk(17100,dim=1).indices.numpy()[:,:200]
        print('tied',ties,'different prefixes',sum((p!=q).any(1)),'different members',sum((np.sort(p)!=np.sort(q)).any(1)))
        if not ties:np.testing.assert_array_equal(p,q)
    y,_,deep,b,_=rows('W');F=np.concatenate([read(i,np.load(d/'role_b1channel.npz'))[1] for i in range(2)])[[5,7]]
    full,top=F[:,:,0],F[:,:,2];rise=full[1]>full[0];loss=(top[0]>0)&(top[1]==0)
    for name,m in [('deep',deep&b),('all',y>=0)]:
        sel=m&loss
        print(name,'losses',sel.sum(),'improved',(sel&rise).sum(),'before after top200 empty',np.sum(top[:,m]==0,1))
        summary(y,name+' loss and gain',np.where(m,(rise&loss).astype(float),np.nan))
        summary(y,name+' among losses',np.where(sel,rise.astype(float),np.nan))
        summary(y,name+' loss AP',np.where(sel,full[1]-full[0],np.nan))
        summary(y,name+' P200',np.where(m,F[1,:,3]-F[0,:,3],np.nan))
if __name__=='__main__':report()
