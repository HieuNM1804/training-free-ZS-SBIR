"""Separate native CLS location mass from its coupling with individual heads."""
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
        z=reader.blocks[-2](z);n=z.shape[1];buf=[]
        h=last.ln_2.register_forward_pre_hook(lambda _,x:buf.append(x[0][0].clone()))
        try:base=project(last(z)[0])
        finally:h.remove()
        assert t.equal(base,cache[j:j+n].cuda())
        x=buf[0];inp=F.linear(last.ln_1(z),att.in_proj_weight,att.in_proj_bias)
        Q,K,V=[b.transpose(0,1).reshape(n,50,12,64).transpose(1,2) for b in inp.chunk(3,-1)]
        a=((Q[:,:,:1]@K.mT)/8).softmax(-1)
        check=z[0]+att.out_proj((a@V).flatten(1))
        A=a[:,:,0,1:].double();r=A.sum(2,keepdim=True);c=A.sum(1,keepdim=True)
        C=r*(c/c.sum(2,keepdim=True));U=(r/49).expand_as(A)
        obs=[(x-check).abs().max(),(C.sum(1,True)-c).abs().max()]
        out=[base];meas=[]
        for M in (C,U):
            obs.append((M.sum(2,True)-r).abs().max())
            inc=(((M-A).unsqueeze(2)@V[:,:,1:].double()).flatten(1))
            pre=x+F.linear(inc,att.out_proj.weight.double()).float()
            direct=z[0]+att.out_proj((t.cat([a[:,:,:,0:1],M.float().unsqueeze(2)],3)@V).flatten(1))
            obs.append((pre-direct).abs().max())
            f=project(pre+last.mlp(last.ln_2(pre)))
            out.append(f);meas.extend([(base*f).sum(1),.5*(M-A).abs().sum(2).mean(1)])
        err.append(t.stack(obs));stats.append(t.stack(meas,1));rows.append(t.stack(out,1));j+=n
        if j%4096==0 or j==len(cache):print('CLS',j,flush=True)
    e=t.stack(err).amax(0);assert j==len(cache) and e.max()<5e-5 and e[[1,2,4]].max()<1.e-12
    return t.cat(rows),e,t.cat(stats).mean(0)

@t.inference_mode()
def run(path=__file__):
    reader=wb.setup();r,c=nt.cached();tag=Path(path).stem
    B=tag=='role_breverse';k='B' if B else 'N'
    if B:m=pv.rebuild(*c['W'])
    else:T=c['N'].cuda()
    err=[];changes=[];features=[]
    for i,key in enumerate(['q','g']):
        X,e,cos=extract(reader,io.paths()[i],c[key]);err.append(e)
        f=[];top=[]
        for x in X.unbind(1):
            x=x.contiguous()
            if B:
                top.append((x.double()@m.output_atoms.T if i else source(m,x)).argmax(1))
                f.append(x if i else pv.query(m,x,601,30.))
            else:
                a=t.empty(len(x),T.size(1),device='cuda',dtype=x.dtype)
                for l in range(0,len(x),512):
                    a[l:l+512]=(100*(x[l:l+512]@T[i].T)).softmax(1)
                top.append(a.argmax(1));f.append(a)
        changes.append(t.cat([cos,t.stack([(u!=top[0]).float().mean() for u in top[1:]])]))
        features.append(f)
    Q,G=features;out=[];g=t.from_numpy(r['g']);y=g[r['s']]
    for i,j in [(0,0),(1,0),(2,0),(0,1),(0,2)]:
        S=t.empty(len(y),len(g))
        for l in range(0,len(y),64):S[l:l+64]=(Q[i][l:l+64]@G[j].T).cpu()
        row=[]
        for M,u,w in [(S,y,g),(S.T,g,y)]:
            z=[]
            for l in range(0,len(u),64):
                h=slice(l,l+64);b=M[h].contiguous()
                z.append(t.cat([metric.evaluate.batched_metrics(b,u[h],w,a,k) for a,k in [(0,100),(200,200)]],1))
            row.append(t.zeros(25,4,dtype=t.double).index_add_(0,u.long(),t.cat(z).double()))
        del S,M
        out.append(t.stack(row));print(i,j,out[-1].sum(1)[:,0],flush=True)
    np.savez_compressed(io.OUT/(tag+'.npz'),sums=t.stack(out).numpy(),check=t.stack(err).cpu().numpy(),code=io.sha(path),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),wb=io.sha(wb.__file__),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
