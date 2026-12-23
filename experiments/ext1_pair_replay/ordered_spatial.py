"""Ext-1, original single RGB input, final spatial order intervention and controls."""
from pathlib import Path
from .radial import io,torch,np,metric,normalize
from . import native_ties as nt,refine_measure as rm,ordered_route as m

def read_all(c):
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v=reader.visual
    bank=io.fixed.filters(reader);last=reader.blocks[-1]
    mu,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    rows={};err=torch.zeros(10,device='cuda',dtype=torch.double)
    for key,paths in zip(('q','g'),io.paths()):
        all_rows=[];measures=[]
        for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True)):
            sl=slice(64*j,64*(j+1))
            pixels=b.cuda().permute(0,3,1,2).contiguous().float()/255
            h=v.conv1((pixels-mu)/sd).flatten(2).transpose(1,2)
            seq=v.ln_pre(torch.cat((v.class_embedding.expand(len(h),1,-1),h),1)+v.positional_embedding).transpose(0,1)
            for layer in reader.blocks[:-1]:seq=layer(seq)
            prob,value,f=m.terms(last,seq,bank)
            a=prob[...,1:].double();total=a.sum(-1,keepdim=True)
            iso=m.ordered_projection(a,f)
            uniform=total.expand_as(a)/a.size(-1)
            fixed=f.double().softmax(-1)*total
            err[:6]=torch.maximum(err[:6],m.projection_test(a,f,iso))
            def finish(z):
                P=torch.cat([prob[...,:1],z.float()],-1)
                return m.finish(v,last,seq,P,value)
            ref=normalize(v.ln_post(last(seq)[0])@v.proj,dim=1)
            err[6]=torch.maximum(err[6],(ref-c[key][sl].cuda()).abs().max())
            err[7]=torch.maximum(err[7],(finish(a)-ref).abs().max())
            desc=torch.stack([ref,finish(iso),finish(fixed),finish(uniform)],1)
            if j%64==0:
                single=m.encode_last(v,last,seq[:,:1],bank)
                err[8]=torch.maximum(err[8],(desc[:1,1]-single).abs().max())
                err[9]=torch.maximum(err[9],(desc[:,1]-m.encode_last(v,last,seq,bank)).abs().max())
                print(key,j,err.cpu().numpy(),flush=True)
            # Diagnostics, never used in the descriptor or similarity.
            def variation(z):return .5*(z-a).abs().sum(2).mean(1)
            def energy(z):return (z-uniform).square().sum((1,2))
            diag=torch.stack([variation(iso),variation(fixed),variation(uniform),energy(iso)/energy(a),
                total.mean((1,2)),1-(desc[:,0]*desc[:,1]).sum(1)],1)
            all_rows.append(desc.cpu());measures.append(diag.cpu())
        rows[key]=torch.cat(all_rows)
        rows[key+'diag']=torch.cat(measures)
    assert err[:6].max()<1.e-10 and err[6:].max()<1.e-5
    rows['err']=err.cpu()
    assert not any(p.requires_grad or p.grad is not None for p in v.parameters())
    return rows

def measure(Q,G,g,s):
    y=g[s];gd=g.cuda();rows=[]
    for i in range(0,len(Q),64):
        sl=slice(i,i+64)
        scores=Q[sl]@G.T
        assert scores.min()>=0 and scores.max()<1.00001
        low_high=nt.bounds(scores,gd==y[sl,None].cuda())
        val=metric.evaluate.batched_metrics(scores.cpu(),y[sl],g,0,100)
        if i%4096==0:
            a=metric.metrics.evaluate_batch(list(zip(scores.cpu(),y[sl],strict=True)),g,0,100)
            torch.testing.assert_close(val,a,atol=1e-6,rtol=0)
        rows.append(torch.cat([val.double(),low_high.cpu()],1))
    return torch.cat(rows).numpy()

def aggregate(x,y):
    return np.stack([np.bincount(y,weights=v,minlength=25) for v in x.T],1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached()
    meta={'code':io.sha(__file__),'m':io.sha(m.__file__),'ref':io.sha(io.OUT/'native_support.npz'),
        'nt':io.sha(nt.__file__),'rm':io.sha(rm.__file__),'ev':io.sha(metric.evaluate.__file__),
        'fixed':io.sha(io.fixed.__file__),'gpu':torch.cuda.get_device_name()}
    cache=io.META/'ordered_spatial.pt'
    if cache.exists():
        u=torch.load(cache,map_location='cpu',weights_only=True)
        assert u['meta']==meta
        rows=u['rows']
    else:
        rows=read_all(c)
        torch.save(dict(meta=meta,rows=rows),cache)
    print('descriptors stored',rows['err'],flush=True)
    T,mu=rm.bank(c)
    # Labels first used below, after independent encoding.
    g=torch.from_numpy(r['g']).long();s=torch.from_numpy(r['s']).long()
    y=g[s].numpy()
    table={};full={}
    def encode(key,j):
        v=rows[key][:,j].contiguous().cuda()
        return rm.embed(v,T[int(key=='g')],mu,False)
    def assess(tag,q,g0):
        x=measure(q,g0,g,s)
        print(tag,x.mean(0),flush=True)
        table[tag]=aggregate(x,y);full[tag]=x
    Q=encode('q',0);G=encode('g',0)
    assess('NN',Q,G)
    base=np.load(io.OUT/'refine_audit.npz')
    mx=np.max(abs(full['NN']-base['candidate'][:,:4]),axis=0)
    print('N baseline replay error',mx,flush=True)
    assert mx.max()<1.e-6
    P=encode('q',1);H=encode('g',1)
    assess('PP',P,H);assess('PN',P,G);assess('NP',Q,H)
    del Q,G,P,H
    for j,label in [(2,'FF'),(3,'UU')]:assess(label,encode('q',j),encode('g',j))
    temp=io.OUT/'ordered_spatial_queries.npz'
    np.savez_compressed(temp,**full)
    out=io.OUT/'ordered_spatial.npz'
    np.savez_compressed(out,**meta,**table,err=rows['err'].numpy(),mx=mx,
        qdiag=aggregate(rows['qdiag'].numpy(),y),gdiag=aggregate(rows['gdiag'].numpy(),r['g']),
        features=io.sha(cache),queries=io.sha(temp),base=io.sha(io.OUT/'refine_audit.npz'))
    print('saved',io.sha(out),flush=True)
if __name__=='__main__':run()
