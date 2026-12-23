"""Reverse the natural experiment and test direction cancellation without choosing a word."""
from pathlib import Path
from .radial import io,torch,np,normalize,freeze
from . import native_ties as nt,refine_measure as rm,ordered_route as m
from . import route_transfer as rt,route_mediation as pm, route_reversal as rr
from torch.nn import functional as F

def states(v,last,seq,bank):
    w,value,f=m.terms(last,seq,bank)
    a=w[:,:,1:];t=a.double().sum(2,keepdim=True);b=(f.double().softmax(-1)*t).float()
    def state(weights):
        ww=torch.cat([w[:,:,:1],weights],2)
        h=seq[0]+last.attn.out_proj((ww.unsqueeze(2)@value).reshape(len(value),-1))
        return h,last.mlp(last.ln_2(h))
    H0,M0=state(a);H1,M1=state(b)
    def cls(z):return normalize(v.ln_post(z)@v.proj,dim=-1)
    combos=[cls(z) for z in [H0+M0,H1+M0,H0+M1,H1+M1,H0,H1]]
    z=last.ln_1(seq).transpose(0,1);att=last.attn
    V=F.linear(z[:,1:],att.in_proj_weight.chunk(3)[2]).reshape(len(z),49,12,64).transpose(1,2)
    op={'out':att.out_proj.weight.double(),'gain':v.ln_post.weight.double(),'proj':v.proj.double()}
    def patch(weights):return normalize(freeze.pool(V.double(),weights.double(),op),dim=-1)
    # Conditional native patch attention, exact query and key equations used by route_transfer.
    w0,w1,_=att.in_proj_weight.chunk(3);b0,b1,_=att.in_proj_bias.chunk(3)
    q=F.linear(z[:,0],w0,b0).reshape(len(z),12,1,64)
    k=F.linear(z[:,1:],w1,b1).reshape(len(z),49,12,64).transpose(1,2)
    n=((q@k.transpose(-1,-2)).squeeze(2)/8).softmax(-1)
    def linear(u):
        x=u.double()
        return ((x-x.mean(1,keepdim=True))*op['gain'])@op['proj']
    rest=[patch(a),patch(b),patch(f.softmax(-1)),patch(n),
          linear(H1.double()-H0.double()),linear(M1.double()-M0.double())]
    return torch.stack(combos+rest,1).double()

def metrics(Z,T,lab):
    U=T.double()-T.double().mean(0)
    gram=U.T@U*(100**2/len(U))
    rows=[];products=[]
    y=torch.as_tensor(lab,device=Z.device,dtype=torch.long)
    def sums(v):
        return torch.zeros((25,v.size(1)),device=Z.device,dtype=torch.double).index_add_(0,y,v)
    err=0.
    for D,M in [(Z[:,10],Z[:,11]),(.5*((Z[:,1]-Z[:,0])+(Z[:,3]-Z[:,2])),.5*((Z[:,2]-Z[:,0])+(Z[:,3]-Z[:,1])))]:
        for text in (False,True):
            X=D@gram if text else D
            Y=M@gram if text else M
            d=(D*X).sum(1);h=(M*Y).sum(1);j=(D*Y).sum(1)
            assert d.min()>1.e-16 and h.min()>0
            if text:
                explicit=((D[:13]@U.T)*(M[:13]@U.T)).mean(1)*100**2
                err=max(err,float((explicit-j[:13]).abs().max()))
            r=d+h+2*j
            vals=torch.stack([d,h,j,r,-j/d,r/d,(j<0).double(),(r<d).double(),j/(d*h).sqrt()],1)
            rows.append(sums(vals))
            products.append(sums(D)@sums(Y).T)
    return torch.stack(rows).cpu().numpy(),torch.stack(products).cpu().numpy(),err

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ref=np.load(io.OUT/'route_reversal_details.npz')
    cache=io.META/'ordered_spatial.pt';assert io.sha(cache)=='ae6d6f423243cdfb43c87cfa976b300fc984c8f9c40aaa0ae704e1cf77239351'
    old=torch.load(cache,map_location='cpu',mmap=True,weights_only=True)['rows']
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual;last=reader.blocks[-1];bank=io.fixed.filters(reader)
    mean,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    y=g[s];ix=torch.arange(len(g),device='cuda')
    ff=lambda k:old[k][:,2].contiguous().cuda()
    targets=(rt.targets(ff('g'),g,ix,y,s),rt.targets(ff('q'),y,s,g,ix))
    out={};err=np.zeros(5)
    for k,(key,paths) in enumerate(zip(('q','g'),io.paths())):
        blocks=[]
        for i,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True)):
            x=b.cuda().permute(0,3,1,2).contiguous().float()/255
            h=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
            seq=v.ln_pre(torch.cat((v.class_embedding.expand(len(h),1,-1),h),1)+v.positional_embedding).transpose(0,1)
            for layer in reader.blocks[:-1]:seq=layer(seq)
            blocks.append(states(v,last,seq,bank))
            if i%128==0:print(key,i,flush=True)
        Z=torch.cat(blocks);del blocks
        err[:2]=np.maximum(err[:2],(Z[:,[0,3]]-old[key][:,[0,2]].cuda()).abs().amax((0,2)).cpu().numpy())
        lab=r['g'][r['s']] if k==0 else r['g']
        A=ref[key]
        X=pm.measure(Z[:,:9],T[k],mu,torch.from_numpy(A).cuda()).cpu().numpy()
        forward=pm.stats(X,lab,A)
        prev=np.load(io.OUT/('route_path_'+key+'.npz'))['x']
        err[2]=max(err[2],np.max(abs(prev-X)))
        err[3]=max(err[3],float(abs(pm.measure(Z[:,[9]],T[k],mu,torch.from_numpy(A).cuda()).cpu().numpy()[:,:,0]-A[:,2:,5]).max()))
        assert err.max()<1.e-5
        # Select names from FF and evaluate the native patch readout as the challenger.
        table=rr.compare(ff(key),Z[:,[8,8,9,9,9]],T if k==0 else T.flip(0),mu,targets[k])
        X=pm.measure(Z[:,[3,2,1,0,5,4,7,6,9]],T[k],mu,torch.from_numpy(table).cuda()).cpu().numpy()
        reverse=pm.stats(X,lab,table)
        out[key+'f']=forward[:,0,:,:]
        out[key+'b']=reverse[:,0,:,:]
        out[key+'m'],out[key+'p'],e=metrics(Z,T[k],lab);err[4]=max(err[4],e)
        file=io.META/('symmetric_'+key+'.pt')
        torch.save(Z.float().cpu(),file)
        out[key+'file']=io.sha(file)
        print(key,err,out[key+'m'].sum(1)[:,:4],flush=True)
    assert err.max()<1e-5
    np.savez_compressed(io.OUT/'route_symmetric.npz',**out,err=err,code=io.sha(__file__),
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),m=io.sha(m.__file__),rr=io.sha(rr.__file__),
        rt=io.sha(rt.__file__),pm=io.sha(pm.__file__),cache=io.sha(cache),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
