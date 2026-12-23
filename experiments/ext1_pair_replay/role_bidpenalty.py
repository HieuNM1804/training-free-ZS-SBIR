"""Hold the rank penalty fixed separately at each positive photo in a 2x2 design."""
import os
from .role_b1spectrum import inv,swap_order,t,io,nt,pv,np,metric

def tally(score,y,lab,idx):
    V=((score+1)*.5).clamp(t.finfo(score.dtype).eps,1.)
    order=V.topk(17100,2).indices.cuda();hit=lab[order]==y.cuda()[:,None,None]
    axis=t.arange(1,17101,dtype=t.int32,device='cuda')
    R=t.empty_like(order,dtype=t.int32).scatter_(2,order,axis.expand_as(order))
    pos=idx[y.cuda().long()];valid=pos>=0;length=valid.sum(1)
    r=R.gather(2,pos.clamp_min(0).long()[:,None].expand(-1,4,-1)).double()
    m=(~hit).cumsum(2).gather(2,r.long()-1).double()*valid[:,None]
    a=1/(r*length[:,None,None]);loss=(m*a).sum(2)
    signs=t.tensor([-1.,1.,1.,-1.],device='cuda')[None,:,None]
    terms=[1-loss]
    for w in [a.mean(1,True),a.log().mean(1,True).exp(),1/(a.reciprocal().mean(1,True))]:
        number=(m*signs*w).sum((1,2));penalty=(m*signs*(a-w)).sum((1,2))
        terms.append(t.stack([number,penalty],1))
    terms.append(((m*signs).sum((1,2))/(length*(17100-length)))[:,None])
    return t.cat(terms,1).cpu().numpy()

@t.inference_mode()
def run(dev):
    io.setup();t.set_num_threads(2);ref,c=nt.cached();q,g=c['q'].cuda(),c['g'].cuda();Q,F=c['W'].cuda()
    model=pv.rebuild(*c['W']);A=model.output_atoms
    query=swap_order(inv.source(model,q).softmax(1),(100*(q@Q.T)).softmax(1).double())
    gallery=swap_order(g.double()@A.T,(100*(g@F.T)).softmax(1).double())
    _,lab,src=io.labels();y=lab[src];lab=lab.int().cuda();idx=t.full((25,800),-1,dtype=t.int32,device='cuda')
    for i in range(25):
        p=t.where(lab==i)[0];assert 0<len(p)<=800;idx[i,:len(p)]=p.int()
    rows=[]
    for l in (0,1):
        pairs=[]
        for i in [l,l+2]:
            p=query[i];raw=p@A;norm=raw.norm(dim=1,keepdim=True)
            for j in [2*dev,2*dev+1]:
                if j==0:
                    X=pv.query(model,q,601,30.) if i==0 else t.nn.functional.normalize(raw,dim=1).float()
                    Y=g
                else:X,Y=(p/norm if j==2 else p).float(),gallery[j].float()
                pairs.append((X,Y))
        chunks=[]
        for h in range(0,len(q),64):
            score=t.stack([(x[h:h+64]@v.T).cpu() for x,v in pairs],1).contiguous()
            chunks.append(tally(score,y[h:h+64],lab,idx))
            if h%4096==0:print(dev,l,h,flush=True)
        rows.append(np.concatenate(chunks));print(l,rows[-1].mean(0),flush=True)
    np.savez_compressed(io.OUT/('role_'+('bn'[dev])+'idpenalty.npz'),data=rows,code=io.sha(__file__),ck=io.visual.CHECKPOINT_SHA,dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),cache=ref['cache'],ev=io.sha(metric.evaluate.__file__),body=io.sha(inv.__file__))
if __name__=='__main__':run(0)
