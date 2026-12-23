"""Factor the patch value update of MLP 11 at fixed native CLS routing."""
import os
from pathlib import Path
from torch.nn import functional as F
from .role_ztrace import io,t,np,metric,nt,wb
from .role_b1inverse import pv,source

def extract(reader,paths,cache):
    v=reader.visual;last=reader.blocks[-1];att=last.attn
    rows=[];err=[];stats=[];j=0
    def project(z):return F.normalize(v.ln_post(z)@v.proj,dim=-1)
    for z in wb.image_states(reader,paths):
        layer=reader.blocks[-2];pre11=[]
        handle=layer.ln_2.register_forward_pre_hook(lambda _,x:pre11.append(x[0][1:].clone()))
        try:z=layer(z)
        finally:handle.remove()
        n=z.shape[1];buf=[]
        h=last.ln_2.register_forward_pre_hook(lambda _,x:buf.append(x[0][0].clone()))
        try:base=project(last(z)[0])
        finally:h.remove()
        assert t.equal(base,cache[j:j+n].cuda())
        x=buf[0];inp=F.linear(last.ln_1(z),att.in_proj_weight,att.in_proj_bias)
        Q,K,V=[b.transpose(0,1).reshape(n,50,12,64).transpose(1,2) for b in inp.chunk(3,-1)]
        a=((Q[:,:,:1]@K.mT)/8).softmax(-1)
        check=z[0]+att.out_proj((a@V).flatten(1))
        old=F.linear(last.ln_1(pre11[0]),att.in_proj_weight[1536:],att.in_proj_bias[1536:])
        old=old.transpose(0,1).reshape(n,49,12,64).transpose(1,2)
        delta=V[:,:,1:].double()-old.double();mu=delta.mean(2,True)
        out=[base];obs=[(x-check).abs().max()];pres=[]
        for cut in (mu.expand_as(delta),delta-mu,delta):
            diff=(a[:,:,:,1:].double()@cut).flatten(1)
            pre=x-F.linear(diff,att.out_proj.weight.double()).float();pres.append(pre)
            val=V.clone();val[:,:,1:]=(V[:,:,1:].double()-cut).float()
            direct=z[0]+att.out_proj((a@val).flatten(1));obs.append((pre-direct).abs().max())
            out.append(project(pre+last.mlp(last.ln_2(pre))))
        obs.append((pres[0]+pres[1]-x-pres[2]).abs().max())
        err.append(t.stack(obs));rows.append(t.stack(out,1));j+=n
        if j%4096==0 or j==len(cache):print('matched',j,flush=True)
    e=t.stack(err).amax(0);assert j==len(cache) and e.max()<5e-5
    return t.cat(rows),e,None

@t.inference_mode()
def run(path=__file__):
    reader=wb.setup();r,c=nt.cached();tag=Path(path).stem
    B=tag=='role_bpatchwrite';k='B' if B else 'N'
    if B:m=pv.rebuild(*c['W'])
    else:T=c['N'].cuda()
    err=[];changes=[];features=[]
    for i,key in enumerate(['q','g']):
        if i:X=c[key].cuda()[:,None,:]
        else:X,e,_=extract(reader,io.paths()[i],c[key]);err.append(e)
        f=[];top=[]
        for x in (X[:,:1] if i else X).unbind(1):
            x=x.contiguous()
            if B:
                top.append((x.double()@m.output_atoms.T if i else source(m,x)).argmax(1))
                f.append(x if i else pv.query(m,x,601,30.))
            else:
                a=t.empty(len(x),T.size(1),device='cuda',dtype=x.dtype)
                for l in range(0,len(x),512):
                    a[l:l+512]=(100*(x[l:l+512]@T[i].T)).softmax(1)
                top.append(a.argmax(1));f.append(a)
        features.append(f)
    Q,G=features;out=[];g=t.from_numpy(r['g']);y=g[r['s']]
    for l in range(0,len(y),64):
        h=slice(l,l+64);row=[]
        for i,j in [(0,0),(1,0),(2,0),(3,0)]:
            s=(Q[i][h]@G[j].T).cpu()
            row.append(t.cat([metric.evaluate.batched_metrics(s,y[h],g,a,b) for a,b in [(0,100),(200,200)]],1))
        out.append(t.stack(row,1))
        if l%4096==0:print(k,l,flush=True)
    x=t.cat(out).double();print(x.mean(0),flush=True)
    a=t.zeros(25,4,4,dtype=t.double).index_add_(0,y.long(),x)
    diff=(x[:,0,:2]-t.from_numpy(r[k][:,:2])).abs()
    np.savez_compressed(io.OUT/(tag+'.npz'),sums=a.numpy(),ap=x[:,:,[0,2]].float().numpy(),maxerr=diff.max(0).values.numpy(),mae=diff.mean(0).numpy(),check=t.stack(err).cpu().numpy(),code=io.sha(path),body=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),wb=io.sha(wb.__file__),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
