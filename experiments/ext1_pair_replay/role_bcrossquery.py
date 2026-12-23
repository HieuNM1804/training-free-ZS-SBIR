from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import metric
from pathlib import Path
import os

@t.inference_mode()
def run(k):
    v=wb.setup().visual;r,c=nt.cached();t.set_num_threads(2)
    g=t.from_numpy(r['g']);src=t.from_numpy(r['s']).long();y=g[src];drawn=t.zeros_like(g,dtype=t.bool);drawn[src]=True;q=c['q'].cuda()
    from .role_b1inverse import pv
    X=pv.query(pv.rebuild(*c['W']),q,601,30.);R=c['g'].cuda()
    D,T=c['N'].cuda()
    if k=='N':R=(100*(R@T.T)).softmax(1)
    tr=t.load(io.META/'trace601_q.pt',weights_only=True,mmap=True,map_location='cpu')
    res=[];bank=[];metrics=[]
    for l in (22,23,24):
        Q=t.cat([normalize(v.ln_post(a[:,l].cuda().contiguous())@v.proj,dim=1) for a in tr.split(64)])
        if l==24:assert t.equal(Q,q)
        Q=pv.query(pv.rebuild(*c['W']),Q,601,30.) if k=='B' else (100*(Q@D.T)).softmax(1)
        ap=[];rank=[]
        for i,h in enumerate(Q.split(64)):
            a=(h@R.T).cpu();ap.append(metric.evaluate.batched_metrics(a,y[64*i:64*i+len(h)],g,0,100))
            rank.append(((a+1)*.5).clamp(min=t.finfo(a.dtype).eps,max=1.).topk(len(g),1).indices.argsort(1).int())
        m=t.cat(ap);vis=t.cat(rank).cuda();out=[]
        if l==24:np.testing.assert_array_equal(m.numpy(),r[k][:,:2])
        bank.append(vis);metrics.append(m);del Q
    for l,(vis,m) in enumerate(zip(bank,metrics)):
        out=[]
        gen=t.Generator(device='cuda').manual_seed(42)
        for i,h in enumerate(q.split(64)):
            sl=slice(i*64,i*64+len(h));order=vis[sl].argsort(1);hits=(y[sl,None]==g).cuda().gather(1,order);neg=(~hits).cumsum(1)
            w=hits.double()*neg/t.arange(1,len(g)+1,device='cuda');loss=w.sum(1)/hits.sum(1)
            w[loss==0,0]=1
            j=t.multinomial(w,2048,replacement=True,generator=gen)
            u=t.rand(j.shape,device='cuda',generator=gen,dtype=t.double)
            n=t.searchsorted(neg,(u*neg.gather(1,j)).long(),right=True)
            a=order.gather(1,j);b=order.gather(1,n)
            assert (abs(loss.cpu()+m[sl,0]-1)<1e-6).all()
            vals=[x for v0 in bank for x in other(v0,src,y,sl,a,b)]
            out.append(t.stack([(x.double().reshape(len(h),2,-1).mean(2)*loss[:,None]).cpu() for x in vals],2).flatten(1))
        res.append(t.cat([m,t.cat(out)],1).numpy());print(l,m.double().mean(0),flush=True);del vis
    res=np.stack(res)
    name='role_'+k.lower()+'crossquery'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=r['ck'],gpu=t.cuda.get_device_name())


def other(vis,src,y,sl,a,b):
    # All rankings were obtained independently. This comparison uses labels only after ranking.
    peer=t.zeros_like(a,dtype=t.float32);cls=t.zeros_like(peer)
    for label in y[sl].unique():
        ix=(y[sl]==label).nonzero().flatten();ix0=ix+sl.start
        others=(y==label).nonzero().flatten();rows=others.cuda()[None,:,None]
        same=(src[others][None]==src[ix0,None]);between=(~same).cuda()
        within=(same & (others[None]!=ix0[:,None])).cuda()
        for start in range(0,a.size(1),256):
            z=slice(start,start+256);hit=(vis[rows,a[ix,None,z]]>vis[rows,b[ix,None,z]])
            for target,mask in [(peer,within),(cls,between)]:
                target[ix,z]=(hit & mask[:,:,None]).sum(1).float()/mask.sum(1,keepdim=True).clamp_min(1)
    return peer,cls
if __name__=='__main__':run('B')
