"""Leave both classes out. All means enter only diagnostics of fixed errors."""
from .routing_class import features, torch, io, np, normalize, score

@torch.inference_mode()
def run():
 data,err=features();t=[]
 for x,v in data:
    old=v;f=normalize(x.double());v=normalize(v.double());h=v-(f*v).sum(1,True)*f
    t.append((x,old,(v-2*h).float()))
 q,p=t;_,gl,src=io.labels();y=gl[src];G=gl.long().cuda();res=[]

 refs=[];N=len(G);ind=torch.arange(N,device='cuda');lab=torch.arange(25,device='cuda');Y=y.long().cuda()
 L=torch.bincount(G);width=int(L.max());cols=ind[None,:].expand(25,-1).masked_fill(G[None,:]!=lab[:,None],N).topk(width,1,largest=False).values
 ok=cols<N;cols=cols.clamp_max(N-1)
 for a,c in [(1,0),(0,1)]:
    Q,V=q[a].double()-q[2*a].double() if a else q[0].double(),p[c].double()-p[2*c].double() if c else p[0].double()
    refs.append(torch.stack([Q[Y==k].mean(0) for k in range(25)])@V.T)
 for start in range(0,len(y),64):
    sl=slice(start,start+64);k=Y[sl];B=len(k);i=cols[k];valid=ok[k];mask=G[None,:]==k[:,None];o=[]
    for a,c,C in [(1,0,refs[0]),(0,1,refs[1])]:
        def read(z):
            s=q[a*z][sl]@p[c*z].T
            top=((s.cpu()+1.)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(N,1,sorted=True).indices.cuda()
            r=torch.empty_like(top).scatter_(1,top,ind.expand_as(top)+1).gather(1,i)
            h=mask.gather(1,top).long().cumsum(1).gather(1,r-1)
            return s.double(),r.double(),h.double(),(r-h).double()
        s0,r0,u0,b0=read(2);s1,r1,u1,b1=read(1)
        A=C.sum(0)-C[k];D=(A-C[G,ind])/23
        H=(A.gather(1,i)[:,None,:]-C[:,i].permute(1,0,2))/23
        def count(s,sign):
            neg=(s+sign*D)[:,cols].masked_fill(~ok[None,:,:],torch.inf).sort(2).values
            pos=s.gather(1,i)[:,None,:]+sign*H
            v=L[None,:,None]-.5*(torch.searchsorted(neg,pos)+torch.searchsorted(neg,pos,right=True))
            return (v*(lab[None,:]!=k[:,None])[:,:,None]).sum(1)
        bc=count(s0,1);bi=count(s1,-1)
        if start==0:
            for h in [0,17,34]:
                alt=ind[G!=k[h]];ix=i[h,valid[h]]
                cls=torch.arange(25,device='cuda')
                use=((cls[:,None]!=k[h])&(cls[:,None]!=G[alt][None,:])).double()/23
                delta=C[:,ix].T@use-(C[:,alt]*use).sum(0)
                for s,z,target in [(s0,1,bc),(s1,-1,bi)]:
                    margin=s[h,ix,None]-s[h,None,alt]+z*delta
                    brute=(margin<0).double().sum(1)+.5*(margin==0).sum(1)
                    torch.testing.assert_close(target[h,valid[h]].double(),brute,atol=1e-10,rtol=1e-10)
        f=(u0+u1)/(2*r0*r1);shared=(b0-bc+bi-b1)/2
        pieces=torch.stack([u0/r0,u1/r1,f*shared,f*(b0-b1-shared),(b0+b1)*(u1-u0)/(2*r0*r1),f*(b0-bc),f*(bi-b1)],2)
        values=(pieces*valid[:,:,None]).sum(1)/L[k,None]
        torch.testing.assert_close(values[:,1]-values[:,0],values[:,2:5].sum(1),atol=1e-12,rtol=1e-12)
        o.append(values)
    res.append(torch.stack(o,1).cpu())
    if start%4096==0:print(start,err,flush=True)
 np.savez_compressed(io.OUT/'routing_switch.npz',x=torch.cat(res).numpy(),code=io.sha(__file__),source=io.sha(__import__(__package__+'.routing_class',fromlist=['']).__file__),gpu=torch.cuda.get_device_name(),err=err,evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()
