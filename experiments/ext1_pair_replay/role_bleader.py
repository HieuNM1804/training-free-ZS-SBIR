"""Falsify a last-MLP photo confidence explanation on Ext-1 only."""
import os
from .role_b1inverse import source,io,t,np,nt,pv,metric,normalize
from . import role_writebind as wb

def matched(u,d):
    order=np.lexsort((d,u));out=np.arange(len(u))
    for ix in np.split(order,1+np.flatnonzero(np.diff(u[order]))):
        pairs=ix[:len(ix)//2*2].reshape(-1,2)
        out[pairs]=pairs[:,::-1]
    return out

def upper(s,hit):
    x=((s+1.)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).contiguous()
    # Positive fp32 order is integer order. Give exact ties to positives.
    rank=(x.view(t.int32)*2+hit.int()).argsort(dim=1,descending=True)
    ok=hit.gather(1,rank)
    return ((ok.cumsum(1)/t.arange(1,x.size(1)+1,device=x.device,dtype=t.double))*ok).sum(1)/ok.sum(1)

def planes(h,c,x):
    q,g=c['q'].cuda(),c['g'].cuda()
    if h=='B':
        m=pv.rebuild(*c['W']);a=m.output_atoms.T
        p=source(m,q).softmax(1)
        return p,g.double()@a,x.double()@a,pv.query(m,q,601,30.),g,(p@a.T).norm(dim=1,keepdim=True)
    qbank,gbank=c[h].cuda()
    def read(z,bank):
        return t.cat([(100*(b@bank.T)).softmax(1) for b in z.split(512)])
    p=read(q,qbank);r=read(g,gbank)
    return p,r,None,p,r,t.ones(len(q),1,device='cuda')

@t.inference_mode()
def run(k):
    reader=wb.setup();t.set_num_threads(2);v=reader.visual
    r,c=nt.cached();lab=t.from_numpy(r['g']);y=lab[r['s']]
    assert (len(y),len(lab))==(14179,17100)
    path=io.META/'trace601_g.pt';states=t.load(path,weights_only=True,mmap=True,map_location='cpu')
    assert states.shape==(len(lab),25,768)
    def readout(i):
        return t.cat([normalize(v.ln_post(b.cuda())@v.proj,dim=1) for b in states[:,i].split(64)])
    assert t.equal(readout(-1),c['g'].cuda())
    x=readout(-2);D={}
    for h in ('BW' if k=='B' else 'N'):
        p,R,pre,Q,G,norm=planes(h,c,x)
        val,idx=R.topk(2,1);u,vv=idx.T;gap=val[:,0]-val[:,1]
        if pre is None:
            bank=c[h][1].cuda()
            before=t.cat([(100*(z@bank.T)).gather(1,ix) for z,ix in zip(x.split(512),idx.split(512))])
        else:before=pre.gather(1,idx)
        rev=before[:,0]<before[:,1]
        perm=matched(u.cpu().numpy(),gap.cpu().numpy());ctrl=rev[perm]
        for key,arr in [('id',idx),('gap',gap),('pre',before),('swap',rev)]:D[h+key]=arr.cpu().numpy()
        D[h+'perm']=perm
        print(h,'reversals',int(rev.sum()),'matched differences',int((rev!=ctrl).sum()),flush=True)
        scores=[];ceilings=[]
        for i in range(0,len(y),64):
            sl=slice(i,i+64);s=Q[sl]@G.T
            delta=(1/p.size(1)-p[sl][:,u])*gap[None,:]/norm[sl]
            end=(s+delta).float();a=t.where(rev,end,s);b=t.where(ctrl,end,s)
            hit=(y[sl,None]==lab[None,:]).cuda();low=t.minimum(s,end)
            opt=t.where(hit,t.maximum(s,end),low)
            group=[s,end,a,b,t.where(hit,s,low),t.where(hit,low,s)]
            scores.append(t.stack([metric.evaluate.batched_metrics(z.cpu(),y[sl],lab,0,100) for z in group]))
            ceilings.append(t.stack([upper(z,hit) for z in (s,t.where(rev,opt,s),opt)]).cpu())
        D[h+'S']=t.cat(scores,1).numpy();D[h+'U']=t.cat(ceilings,1).numpy()
        print(h,D[h+'S'][:,:,0].astype(float).mean(1),D[h+'U'].mean(1),flush=True)
        del p,R,pre,Q,G,norm
    np.savez_compressed(io.OUT/('role_'+k.lower()+'leader.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,trace=io.sha(path),**D)
if __name__=='__main__':run('B')
