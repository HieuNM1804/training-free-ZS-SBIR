"""Endpoint AP loss by positive and by negative, diagnosed after all embeddings are fixed."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False);G=rm.embed(c['g'].cuda(),T[1],mu,False)
    old=G[:,:601]/G[:,:601].sum(1,keepdim=True)
    torch.testing.assert_close(old,(100*(c['g'].cuda()@T[1,:601].T)).softmax(1),atol=4.e-6,rtol=2.e-5)
    top=old.max(1).values
    g=torch.from_numpy(r['g']).long().cuda();y=g[torch.from_numpy(r['s']).long().cuda()]
    n=len(g);den=torch.arange(1,n+1,device='cuda',dtype=torch.double);M=torch.bincount(g)
    loss=torch.zeros(2,4,n,dtype=torch.double,device='cuda');aps=[];worst=0.;prop=0.
    for tag in (0,1):
        rows=[]
        if tag:Q=Q/Q.sum(1,keepdim=True);G=G/G.sum(1,keepdim=True)
        for l in range(0,len(Q),64):
            sl=slice(l,l+64);v=Q[sl]@G.T
            score=v.cpu()
            order=((score+1)*.5).topk(n,dim=1,sorted=True).indices.cuda()
            ok=g[order]==y[sl,None];m=M[y[sl,None]]
            prec=ok.cumsum(1)/den
            ap=(ok*prec).sum(1)/m[:,0];rows.append(ap.cpu())
            if l%4096==0:
                a=metric.evaluate.batched_metrics(score,y[sl].cpu(),g.cpu(),0,100)
                torch.testing.assert_close(a[:,0].double(),ap.cpu(),rtol=0,atol=4e-7)
                print(tag,l,flush=True)
            # The first 601 dimensions are a subset of an already fixed dot product.
            w=(Q[sl,:601]@G[:,:601].T)/v
            assert w.isfinite().all() and w.min()>=0
            prop=max(prop,float(w.max()))
            p=(1-prec)*ok/m; p=p.scatter(1,order,p)
            term=ok/(den*m)
            q=term.flip(1).cumsum(1).flip(1)*(~ok)
            q=q.scatter(1,order,q)
            worst=max(worst,float((p.sum(1)+ap-1).abs().max()),float((q.sum(1)+ap-1).abs().max()))
            for k,z in enumerate((p,q,p*w,q*w)):loss[tag,k].add_(z.sum(0))
        aps.append(torch.cat(rows))
    assert worst<1.e-10 and prop<1.00001
    a=torch.stack(aps).numpy()
    print('AP',a.mean(1),'worst',worst,prop,flush=True)
    np.savez_compressed(io.OUT/'refine_ambiguity.npz',loss=loss.cpu().numpy(),top=top.cpu().numpy(),ap=a,
        err=worst,share=prop,ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),
        rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
