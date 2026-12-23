"""Trace two CLIP naming decisions through the original and swapped sublayers on the same image."""
from pathlib import Path
from .radial import io,torch,np,normalize,freeze
from . import native_ties as nt,refine_measure as rm,ordered_route as m
from torch.nn import functional as F

def parts(v,last,seq,bank):
    w,value,f=m.terms(last,seq,bank)
    t=w[:,:,1:].double().sum(2,keepdim=True)
    a=w[:,:,1:]
    b=(f.double().softmax(-1)*t).float()
    def state(weights):
        ww=torch.cat([w[:,:,:1],weights],2)
        h=seq[0]+last.attn.out_proj((ww.unsqueeze(2)@value).reshape(len(value),-1))
        return h,last.mlp(last.ln_2(h))
    H0,M0=state(a);H1,M1=state(b)
    def cls(z):return normalize(v.ln_post(z)@v.proj,dim=-1)
    combos=[cls(z) for z in [H0+M0,H1+M0,H0+M1,H1+M1,H0,H1]]
    z=last.ln_1(seq).transpose(0,1)
    att=last.attn
    V=F.linear(z[:,1:],att.in_proj_weight.chunk(3)[2]).reshape(len(z),49,12,64).transpose(1,2)
    op={'out':att.out_proj.weight.double(),'gain':v.ln_post.weight.double(),'proj':v.proj.double()}
    def patch(weights):return normalize(freeze.pool(V.double(),weights.double(),op),dim=-1)
    rest=[patch(a),patch(b),patch(f.softmax(-1))]
    return torch.stack(combos+rest,1).double()

def measure(V,T,mu,tab):
    rows=[]
    for j in (2,3):
        a,b=tab[:,j,:2].long().T
        z=100*(V*(T[a].double()-T[b].double())[:,None,:]).sum(-1)
        if j==3:z+=.5*(mu[a].log()-mu[b].log())[:,None]
        rows.append(z)
    return torch.stack(rows,1)

def stats(X,y,A):
    out=[]
    for j in range(2):
        nn,fn,nf,ff,Hn,Hf,pa,pb,f=X[:,j].T
        d=A[:,j+2];a=d[:,6]<0;b=d[:,5]<0
        assert abs(d[:,2]-nn).max()<1.e-4 and abs(f-d[:,6]).max()<1.e-4
        direct=.5*((fn-nn)+(ff-nf));mediated=.5*((nf-nn)+(ff-fn))
        np.testing.assert_allclose(direct+mediated,ff-nn,atol=1.e-10,rtol=0)
        vals=[np.ones(len(y)),b,fn<0,ff<0,(fn<0)&(ff>=0),(fn>=0)&(ff<0),pb<0,Hf<0,
              pa<0,Hn<0,nn,fn,nf,ff,direct,mediated,d[:,3],d[:,3]<0,
              (fn<nn)&(ff>=nn),ff<nn,fn<nn,np.abs(direct),np.abs(mediated)]
        groups=[]
        for mask in [a,a&b,a&~b,~a,np.ones(len(y),bool)]:
            groups.append(np.stack([np.bincount(y,z*mask,minlength=25) for z in vals],1))
        out.append(np.stack(groups))
    return np.stack(out)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    cache=io.META/'ordered_spatial.pt';src=io.OUT/'route_reversal_details.npz'
    assert io.sha(cache)=='ae6d6f423243cdfb43c87cfa976b300fc984c8f9c40aaa0ae704e1cf77239351'
    assert io.sha(src)=='ae6f719aabfc12794c5806c33767c7440d89bf060c0808c777552f17fa53319c'
    old=torch.load(cache,map_location='cpu',mmap=True,weights_only=True)['rows']
    ref=np.load(src)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual;last=reader.blocks[-1];bank=io.fixed.filters(reader)
    mean,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    result={};err=np.zeros(4)
    for k,(key,paths) in enumerate(zip(('q','g'),io.paths())):
        table=ref[key];base=torch.from_numpy(table).cuda();rows=[]
        for i,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True)):
            sl=slice(64*i,64*(i+1))
            x=b.cuda().permute(0,3,1,2).contiguous().float()/255
            h=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
            seq=v.ln_pre(torch.cat((v.class_embedding.expand(len(h),1,-1),h),1)+v.positional_embedding).transpose(0,1)
            for layer in reader.blocks[:-1]:seq=layer(seq)
            V=parts(v,last,seq,bank)
            ref0=old[key][sl].cuda()
            err[:2]=np.maximum(err[:2],(V[:,[0,3]]-ref0[:,[0,2]]).abs().amax((0,2)).cpu().numpy())
            rows.append(measure(V,T[k],mu,base[sl]).cpu())
            if i%128==0:print(key,i,err,flush=True)
        X=torch.cat(rows).numpy()
        err[2]=max(err[2],abs(X[:,:,0]-table[:,2:,2]).max())
        err[3]=max(err[3],abs(X[:,:,8]-table[:,2:,6]).max())
        assert err[:2].max()<1e-5 and err[2:].max()<1e-4
        np.savez_compressed(io.OUT/('route_path_'+key+'.npz'),x=X)
        y=r['g'][r['s']] if k==0 else r['g']
        result[key]=stats(X,y,table)
        print(key,result[key][1,0].sum(0),flush=True)
    np.savez_compressed(io.OUT/'route_mediation.npz',**result,err=err,code=io.sha(__file__),
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),m=io.sha(m.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),cache=io.sha(cache),details=io.sha(src),
        qfile=io.sha(io.OUT/'route_path_q.npz'),gfile=io.sha(io.OUT/'route_path_g.npz'),
        gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
