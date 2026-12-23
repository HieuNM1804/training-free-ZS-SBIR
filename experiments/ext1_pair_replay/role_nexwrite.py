"""Fresh and recipient-excluded class messages at layer eleven."""
import os
from pathlib import Path
from torch.nn import functional as F
from .role_ztrace import io,t,np,metric,nt,wb
from .role_b1inverse import pv

def extract(reader,paths,cache):
    b,last=reader.blocks[-2:];a=b.attn;v=reader.visual
    def read(x):return F.normalize(v.ln_post(last(x)[0])@v.proj,dim=-1)
    rows=[];err=[];stats=[];j=0
    mask=t.eye(50,device='cuda',dtype=t.bool)[1:]
    for z in wb.image_states(reader,paths):
        n=z.shape[1];buf=[]
        h=b.ln_2.register_forward_pre_hook(lambda _,x:buf.append(x[0]))
        try:orig=b(z)
        finally:h.remove()
        base=read(orig);assert t.equal(base,cache[j:j+n].cuda());j+=n
        y=buf[0].transpose(0,1);Z=z.transpose(0,1)
        qkv=F.linear(b.ln_1(z),a.in_proj_weight,a.in_proj_bias)
        Q,K,V=[u.transpose(0,1).reshape(n,50,12,64).transpose(1,2) for u in qkv.chunk(3,-1)]
        L=(Q@K.mT)/8;A=L.softmax(-1)
        def heads(x):return x.transpose(1,2).flatten(2)
        check=Z+a.out_proj(heads(A@V));obs=[(y-check).abs().max()]
        ex=L[:,:,:1].expand(-1,-1,49,-1).masked_fill(mask,-t.inf).softmax(-1)
        obs.extend([(ex.sum(-1)-1).abs().max(),ex[:,:,:,1:].diagonal(dim1=-2,dim2=-1).abs().max()])
        xc=Z[:,:1]+a.out_proj(heads(ex@V));xc=xc+b.mlp(b.ln_2(xc))
        out=[base];row=A[:,:,1:,:1]
        for C in [orig[0][:,None],xc]:
            u=F.linear(b.ln_1(C),a.in_proj_weight[1536:],a.in_proj_bias[1536:])
            u=u.view(n,-1,12,64).transpose(1,2)
            new=y[:,1:]+F.linear(heads(row*(u-V[:,:,:1])),a.out_proj.weight)
            test=Z[:,1:]+a.out_proj(heads(row*u+A[:,:,1:,1:]@V[:,:,1:]))
            obs.append((test-new).abs().max())
            new=new.transpose(0,1).contiguous();new=new+b.mlp(b.ln_2(new))
            out.append(read(t.cat([orig[:1],new])))
        rows.append(t.stack(out,1));err.append(t.stack(obs));stats.append(t.stack([(out[i+1]-out[i]).norm(dim=1) for i in (0,1)],1))
        if j%4096==0:print(j,flush=True)
    assert j==14179
    return t.cat(rows),t.stack(err).amax(0),t.cat(stats)

@t.inference_mode()
def run(path=__file__):
    reader=wb.setup();r,c=nt.cached();tag=Path(path).stem
    B=tag=='role_bexwrite';k='B' if B else 'N'
    if B:m=pv.rebuild(*c['W'])
    else:T=c['N'].cuda()
    err=[];features=[]
    for i,key in enumerate(['q','g']):
        if i:X=c[key].cuda()[:,None,:]
        else:X,e,shift=extract(reader,io.paths()[i],c[key]);err.append(e)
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
    np.savez_compressed(io.OUT/(tag+'.npz'),sums=a.numpy(),shift=shift.float().cpu().numpy(),seed=42,ap=x[:,:,[0,2]].float().numpy(),maxerr=diff.max(0).values.numpy(),mae=diff.mean(0).numpy(),check=t.stack(err).cpu().numpy(),code=io.sha(path),body=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),wb=io.sha(wb.__file__),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
