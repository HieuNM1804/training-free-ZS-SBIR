from pathlib import Path
from .radial import io,torch as t,np,normalize
from . import native_ties as nt

def extract(reader,paths,ref):
    v=reader.visual;block=reader.blocks[-1];buf=[];rows=[]
    assert not any(p.requires_grad for p in v.parameters())
    a=block.mlp[0].register_forward_hook(lambda m,x,y:buf.append(y[0].clone()))
    b=block.mlp[2].register_forward_pre_hook(lambda m,x:buf.append(x[0][0].clone()))
    mean,sd=[t.tensor(s,device='cuda')[:,None,None] for s in (io.CLIP_MEAN,io.CLIP_STD)]
    for im in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=im.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(t.cat([v.class_embedding.expand(len(z),1,-1),z],1)+v.positional_embedding).transpose(0,1)
        for m in reader.blocks:z=m(z)
        assert len(buf)==2*(len(rows)+1);rows.append(normalize(v.ln_post(z[0])@v.proj,dim=1))
    a.remove();b.remove();assert t.equal(t.cat(rows),ref.cuda());print('exact',len(ref),flush=True)
    return [t.cat(buf[j::2]) for j in range(2)]

def assess(X,Y,s,lab):
    A=X.double()@Y.double().T;idx=t.arange(len(s),device=s.device);wt=1/s.bincount()[s].double()
    H=A.new_zeros(2500,2500).index_add_(0,s,A*wt[:,None]);out=[]
    cl=lab[s];alt=t.arange(2500,device=s.device).reshape(25,100).roll(1,1).flatten();g=t.arange(2500,device=s.device)
    for l in (g,alt):
        V=H[:,l];m=V.diag();win=.5+.5*(m[:,None]+m-V-V.T).sign()
        mean=win.reshape(25,100,25,100).mean((1,3));mean.diagonal().copy_((mean.diag()*100-.5)/99)
        single=A.new_zeros(625);own=A[idx,l[s]]
        for j in range(0,len(s),384):
            i=idx[j:j+384,None];d=own[i]+own[None,:]-A[i,l[s][None,:]]-A[idx[None,:],l[s[i]]]
            Z=(.5+.5*d.sign())*wt[i]*wt[None,:]*(s[i]!=s[None,:]);single.index_add_(0,(25*cl[i]+cl[None,:]).flatten(),Z.flatten())
        single=single.reshape(25,25);single.diagonal().mul_(100/99);out.append(t.stack([single/10000,mean]))
    return t.stack(out).cpu().numpy()

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached()
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];reader=io.visual.VisualReadouts(ck);v=reader.visual
    q,g=io.paths();X,H=extract(reader,q,c['q']);Y,J=extract(reader,g,c['g'])
    ids,s=np.unique(r['s'],return_inverse=True);s=t.tensor(s,dtype=t.long,device='cuda')
    labels=t.tensor(r['g'][ids],dtype=t.long,device='cuda');ord=labels.argsort(stable=True)
    s=ord.argsort()[s];ids=ids[ord.cpu().numpy()];labels=labels[ord]
    assert (labels==t.arange(25,device='cuda').repeat_interleave(100)).all()
    A=t.cat([X,Y[ids]]).double();D=t.cat([H,J[ids]]).double();del X,Y,H,J
    W=reader.blocks[-1].mlp[2].weight.T.double();P=v.proj.double()*v.ln_post.weight.double()[:,None];B=W@(P-P.mean(0))
    tags=[];rows=[];errors=[];sv=[]
    def test(k,a):
        row=[]
        for z in (a,normalize(a,dim=1)):
            row.append(assess(z[:len(s)],z[len(s):],s,labels))
        tags.append(k);rows.append(row);print(k,np.diagonal(np.array(row)[:,0],axis1=-2,axis2=-1).mean(-1).tolist(),flush=True)
    for k,w in [('strict',W),('post',B)]:
        u,a,_=t.linalg.svd(w.cpu(),full_matrices=False);u=u.cuda();sv.append([float(a.min()),float(a.max())]);assert a.min()>1e-12
        h=D@u;null=D-h@u.T
        err=((null@w).abs().max()/(D@w).abs().max()).item();assert err<1e-8;errors.append(err)
        test(k+'-null',null);test(k+'-row',h);test(k+'-write',D@w)
        for i in (42,43,44):
            rng=t.Generator().manual_seed(i);U=t.linalg.qr(t.randn(w.shape,generator=rng,dtype=t.double)).Q.cuda()
            test(k+'-rand'+str(i),D-(D@U)@U.T)
    test('pre',A);test('hidden',D);test('CLS',t.cat([c['q'],c['g'][ids]]).cuda().double())
    np.savez_compressed(io.OUT/'role_ffnnull.npz',a=rows,tags=tags,err=errors,sv=sv,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name(),ck=io.sha(ck))
if __name__=='__main__':run()
