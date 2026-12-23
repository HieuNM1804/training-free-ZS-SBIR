"""Leave both classes out. All means enter only diagnostics of fixed errors."""
from .routing_class import features, torch, io, np, normalize, score

@torch.inference_mode()
def run():
 data,err=features();t=[]
 for x,v in data:
    f=normalize(x.double());v=normalize(v.double());h=v-(f*v).sum(1,True)*f
    t.append((x.double(),h,normalize(h)))
 q,p=t;_,gl,src=io.labels();y=gl[src];G=gl.long().cuda();res=[]
 refs=[]
 for a,c in [(1,0),(0,1),(2,0),(0,2)]:
    means=torch.stack([q[a][y.cuda()==i].mean(0) for i in range(25)])
    refs.append((q[a],p[c],means@p[c].T))
 R=torch.arange(1,len(gl)+1,device='cuda',dtype=torch.double)
 for start in range(0,len(y),64):
    sl=slice(start,start+64);k=y[sl].long().cuda();i=src[sl].cuda();b=torch.arange(len(i),device='cuda')
    s=data[0][0][sl]@data[1][0].T
    o=((s.cpu()+1.)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(len(gl),1,sorted=True).indices.cuda()
    g=G[o];pos=g==k[:,None];P=pos.sum(1);n=pos.long().cumsum(1);w=pos.double()/P[:,None]/R
    W=(1.-pos.double())*w.flip(1).cumsum(1).flip(1);H=w*(R-n)
    assert (H.sum(1)-W.sum(1)).abs().max()<1e-10
    r=torch.where(pos,R.long()-1,len(gl)).topk(800,1,largest=False,sorted=True).values
    ids=o.gather(1,r.clamp_max(len(gl)-1));wp=w.gather(1,r.clamp_max(len(gl)-1))*(r<len(gl))
    assert P.max()<=800
    cols=[]
    for Q,V,C in refs:
        A=C.sum(0)-C[k];D=(A.gather(1,o)-C[g,o])/23
        B=(A.gather(1,ids)[:,None,:]-C[:,ids].permute(1,0,2))/23
        tail=(B*wp[:,None,:]).flip(2).cumsum(2).flip(2)
        tail=torch.nn.functional.pad(tail,(0,1));right=(tail[b[:,None],g,n]*~pos).sum(1)
        common=right-(D*W).sum(1)
        change=Q[sl]@V.T;native=(change.gather(1,o)*(H-W)).sum(1)
        def instance(m):return (P*m[b,i]-(m.gather(1,o)*pos).sum(1))/(P-1)
        if start==0:
            for z in [0,7,23,53]:
                ix=ids[z,:P[z]];ranks=r[z,:P[z]]
                wrong=torch.where(~pos[z,:ranks.max()])[0];jg=o[z,wrong]
                if len(wrong)==0: continue
                cls=torch.arange(25,device='cuda')
                use=((cls[:,None]!=k[z])&(cls[:,None]!=G[jg][None,:])).double()/23
                avg=C[:,ix].T@use-(C[:,jg]*use).sum(0)
                brute=((avg*(ranks[:,None]>wrong[None,:]))*wp[z,:len(ix),None]).sum()
                torch.testing.assert_close(common[z],brute,atol=1e-10,rtol=1e-10)
        cols.append(torch.stack([native,common,instance(change),instance(A/24)],1))
    res.append(torch.stack(cols,1).cpu())
    if start%4096==0:print(start,err,flush=True)
 np.savez_compressed(io.OUT/'routing_common.npz',x=torch.cat(res).numpy(),code=io.sha(__file__),source=io.sha(__import__(__package__+'.routing_class',fromlist=['']).__file__),gpu=torch.cuda.get_device_name(),err=err,evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()
