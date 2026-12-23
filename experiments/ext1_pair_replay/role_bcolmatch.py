"""Match JS per head to test direction effects at common distance."""
import os
from pathlib import Path
from torch.nn import functional as F
from .role_ztrace import io,t,np,metric,nt,wb
from .role_b1inverse import pv

def extract(reader,paths,cache):
    v=reader.visual;last=reader.blocks[-1];att=last.attn;j=0;rows=[];err=[];stats=[]
    def project(z):return F.normalize(v.ln_post(z)@v.proj,dim=-1)
    for z in wb.image_states(reader,paths):
        z=reader.blocks[-2](z);n=z.shape[1];buf=[]
        h=last.ln_2.register_forward_pre_hook(lambda _,x:buf.append(x[0][0].clone()))
        try:base=project(last(z)[0])
        finally:h.remove()
        assert t.equal(base,cache[j:j+n].cuda());j+=n
        x=buf[0];inp=F.linear(last.ln_1(z),att.in_proj_weight,att.in_proj_bias)
        Q,K,V=[b.transpose(0,1).reshape(n,50,12,64).transpose(1,2) for b in inp.chunk(3,-1)]
        a=((Q[:,:,:1]@K.mT)/8).softmax(-1);check=z[0]+att.out_proj((a@V).flatten(1))
        q=Q.double();k=K[:,:,1:].double()
        L=(q@k.mT)/8; b=L[:,:,1:].mean(2,True); d=L[:,:,:1]-b
        eps=(d-(q[:,:,:1]-q[:,:,1:].mean(2,True))@k.mT/8).abs().max()
        mass=a[:,:,:,1:].double().sum(-1,True);ref=L[:,:,:1].softmax(-1)
        alt=[];metrics=[];ee=[]
        ends=t.cat((d,b),dim=2).softmax(-1)
        def div(P):
            m=(ref+P)*.5
            return .5*((ref*(ref.log()-m.log())+P*(P.log()-m.log())).sum(-1,True))
        target=div(ends).amin(2,True)
        lo=t.zeros_like(ends[:,:,:,:1]);hi=t.ones_like(lo)
        for _ in range(39):
            mid=(lo+hi)*.5
            far=div(ref+(ends-ref)*mid)>target
            lo=t.where(far,lo,mid);hi=t.where(far,mid,hi)
        probes=ref+(ends-ref)*lo
        ee.append((div(probes)-target).abs().max())
        for prob in probes.split(1,2):
            mid=(prob+ref)/2
            js=((ref*(ref.log()-mid.log())+prob*(prob.log()-mid.log())).sum(-1)*.5).mean((1,2))
            weights=t.cat((a[:,:,:,:1].double(),prob*mass),-1)
            ee.append((weights.sum(-1)-a.double().sum(-1)).abs().max())
            pre=z[0]+att.out_proj((weights.float()@V).flatten(1))
            alt.append(project(pre+last.mlp(last.ln_2(pre))));metrics.append(js)
        rows.append(t.stack([base,*alt],1));stats.append(t.stack(metrics,1))
        err.append(t.stack([(x-check).abs().max(),eps,*ee]))
        if len(rows)%80==0:print(j,flush=True)
    assert j==14179
    return t.cat(rows),t.stack(err).amax(0),t.cat(stats)

@t.inference_mode()
def run(path=__file__):
    reader=wb.setup();r,c=nt.cached();tag=Path(path).stem
    B=tag=='role_bcolmatch';k='B' if B else 'N'
    if B:m=pv.rebuild(*c['W'])
    else:T=c['N'].cuda()
    err=[];features=[]
    for i,key in enumerate(['q','g']):
        if i:X=c[key].cuda()[:,None,:]
        else:X,e,js=extract(reader,io.paths()[i],c[key]);err.append(e)
        f=[]
        for x in (X[:,:1] if i else X).unbind(1):
            x=x.contiguous()
            if B:

                f.append(x if i else pv.query(m,x,601,30.))
            else:
                a=t.empty(len(x),T.size(1),device='cuda',dtype=x.dtype)
                for l in range(0,len(x),512):
                    a[l:l+512]=(100*(x[l:l+512]@T[i].T)).softmax(1)
                f.append(a)
        features.append(f)
    Q,G=features;out=[];g=t.from_numpy(r['g']);y=g[r['s']]
    for l in range(0,len(y),64):
        h=slice(l,l+64);row=[]
        for i,j in [(0,0),(1,0),(2,0)]:
            s=(Q[i][h]@G[j].T).cpu()
            row.append(t.cat([metric.evaluate.batched_metrics(s,y[h],g,a,b) for a,b in [(0,100),(200,200)]],1))
        out.append(t.stack(row,1))
        if l%4096==0:print(k,l,flush=True)
    x=t.cat(out).double();print(x.mean(0),flush=True)
    a=t.zeros(25,3,4,dtype=t.double).index_add_(0,y.long(),x)
    diff=(x[:,0,:2]-t.from_numpy(r[k][:,:2])).abs()
    np.savez_compressed(io.OUT/(tag+'.npz'),sums=a.numpy(),js=js.float().cpu().numpy(),seed=42,ap=x[:,:,[0,2]].float().numpy(),maxerr=diff.max(0).values.numpy(),mae=diff.mean(0).numpy(),check=t.stack(err).cpu().numpy(),code=io.sha(path),body=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),wb=io.sha(wb.__file__),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
