from pathlib import Path
from .radial import io,torch,np,normalize,metric
from . import native_ties as nt,refine_measure as rm

def extract(ck,paths,reference,rng):
    reader=io.visual.VisualReadouts(ck);v=reader.visual;last=reader.blocks[-1]
    assert not any(p.requires_grad for p in v.parameters())
    mean,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    states=[];mid=[]
    hook=last.ln_2.register_forward_pre_hook(lambda mod,args:mid.append(args[0][0].clone()))
    buf=[];cap=last.mlp[0].register_forward_hook(lambda m,x,y:buf.append(y[0].clone()))
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        for block in reader.blocks[:-1]:z=block(z)
        f=last(z)[0];assert len(mid)==1
        a=buf.pop();h=mid.pop();o=(a*.5)@last.mlp[2].weight.T
        states.append(torch.stack([h,o,f]))
    cap.remove();hook.remove();R,O,F=torch.cat(states,1);E=F-R-O
    I=rng.permutation(len(R));J=I.copy();J[I]=np.roll(I,1)
    assert np.all(J!=np.arange(len(R)))
    def read(z):return torch.cat([normalize(v.ln_post(u)@v.proj,dim=1) for u in z.split(64)])
    Z=torch.stack([read(u) for u in [R,R+O,R+E,F,R+(F-R)[J],F+(E[J]-E),F+(O[J]-O)]])
    assert torch.equal(Z[3],reference.cuda())
    err=(R+O+E-F).abs().max().item();assert err<1.e-4
    def write(x):return ((x-x.mean(1,True))*v.ln_post.weight)@v.proj
    A=write(O).double();B=write(E).double()
    def geometry(a,b):
        return [(normalize(a)*normalize(b)).sum(1).mean().item(),float((a+b).norm()/(a.norm()+b.norm()))]
    stats=[err]+geometry(A,B)+geometry(A-A.mean(0),B-B.mean(0))
    print(len(R),'exact',stats,flush=True);return Z,stats

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,g=io.paths();rng=np.random.default_rng(42)
    Q,eq=extract(ck,q,c['q'],rng);G,eg=extract(ck,g,c['g'],rng)
    rows=[];err=0.;_,labels,src=io.labels();y=labels[src];N=len(labels);idx=torch.arange(N);has=torch.bincount(src,minlength=N)>0
    assert len(y)==14179 and N==17100
    for z in (False,True):
        for i,(x,w) in enumerate(zip(Q,G)):
            if z:x,w=rm.embed(x,T[0],mu,False),rm.embed(w,T[1],mu,False)
            vals=[]
            for l in range(0,len(y),64):
                sl=slice(l,l+64);a=y[sl];v=(x[sl]@w.T).cpu();assert v.isfinite().all()
                order=((v+1)*.5).clamp(torch.finfo(v.dtype).eps,1).topk(N,1).indices
                rank=torch.empty_like(order).scatter_(1,order,idx.expand_as(order))
                own=rank.gather(1,src[sl,None].long());win=((rank>own)&has&(labels==a[:,None])).sum(1)/99
                pos=labels[order]==a[:,None];den=torch.arange(1,N+1,dtype=torch.double)
                ap=(pos.cumsum(1)*pos/den).sum(1)/pos.sum(1)
                early=metric.evaluate.batched_metrics(v,a,labels,200,200)[:,0]
                for k,m in [(0,ap),(200,early)]:
                    ref=metric.metrics.evaluate_batch([(v[-1],a[-1])],labels,k,100 if k==0 else k)
                    err=max(err,float(abs(ref[0,0]-m[-1])));assert err<1e-6
                vals.append(torch.stack([ap,early,win],1))
            out=torch.cat(vals);out[:,2]*=1/torch.bincount(src)[src].double()
            rows.append(torch.stack([out[y==k].sum(0) for k in range(25)]).numpy());print(z,i,rows[-1].sum(0)/np.array([len(y),len(y),2500]),flush=True)
            del x,w
    np.savez_compressed(io.OUT/'role_parity.npz',a=np.array(rows).reshape(2,7,25,3),stats=[eq,eg],err=err,code=io.sha(__file__),gpu=torch.cuda.get_device_name(),ck=io.sha(ck),ref=io.sha(io.OUT/'native_support.npz'),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
