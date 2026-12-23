"""Patch writes https://arxiv.org/abs/2310.05916 and KL projection https://aclanthology.org/P16-1228/."""
import os
from pathlib import Path
from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import pv,metric
from .role_bindingdepth import pixels
import torch.nn.functional as F

def project(l,e):
    e=e.double()-e.double().mean(-1,True)
    e=e/e.abs().amax(-1,True).clamp_min(1e-12)
    l=l.double();p=l.softmax(-1)
    def pos(u):return ((l-u*e).softmax(-1)*e).sum(-1,True)>0
    lo=t.zeros_like(e[...,:1]);on=pos(lo);hi=on.double()
    for _ in range(16):hi=t.where(pos(hi),2*hi,hi)
    for _ in range(30):
        h=(lo+hi)/2;g=pos(h);lo=t.where(g,h,lo);hi=t.where(g,hi,h)
    a=(l-hi*e).softmax(-1)
    kl=(a*((l-hi*e).log_softmax(-1)-l.log_softmax(-1))).sum(-1)
    cert=(a*e).sum(-1)
    return a,on.squeeze(-1),kl,cert

def compute(reader,z,perm):
    v=reader.visual;last=reader.blocks[-1];m=last.attn;b=len(z[0]);cache=[]
    hook=last.ln_2.register_forward_pre_hook(lambda module,x:cache.append(x[0][0]))
    try:final=last(z)[0]
    finally:hook.remove()
    def read(x):return normalize(v.ln_post(x)@v.proj,dim=-1)
    def heads(a):return a.transpose(0,1).reshape(b,50,12,64).transpose(1,2)
    q,k,w=map(heads,F.linear(last.ln_1(z),m.in_proj_weight,m.in_proj_bias).chunk(3,-1))
    l=(q[:,:,:1]@k.mT).squeeze(2)/8
    full=l.softmax(-1);p=full[:,:,1:];mass=p.sum(-1,True)
    raw=cache[0];out=m.out_proj
    rec=z[0]+out((full.unsqueeze(2)@w).flatten(1))
    err=(rec-raw).abs().amax()
    u=(read(z[0])@v.proj.T)*v.ln_post.weight
    u=u-u.mean(1,True)
    e=(((u@out.weight).view(b,12,1,64))*w[:,:,1:]).sum(-1)
    images=[read(final)];stats=[]
    for a in [e,-e,e[:,:,perm]]:
        alpha,on,kl,cert=project(l[:,:,1:],a)
        delta=alpha.float()*mass-p
        r=raw+F.linear((delta.unsqueeze(2)@w[:,:,1:]).flatten(1),out.weight)
        images.append(read(r+last.mlp(last.ln_2(r))))
        stats.append(t.stack([on.double().mean(1),kl.mean(1),cert.amax(1),delta.abs().sum(2).mean(1)/2,delta.sum(2).abs().amax(1)],1))
    return t.stack(images,1),t.stack(stats,1),err

@t.inference_mode()
def run(k):
    reader=wb.setup();v=reader.visual;r,c=nt.cached();t.set_num_threads(2)
    assert not any(p.requires_grad for p in v.parameters())
    mu,sd=[t.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
    rows=[];diag=[];errors=[];offset=0
    for rgb in io.threaded_batches(io.Pixels(io.CACHE/'pixels',io.paths()[0]),64,2,True):
        img=(rgb.cuda().permute(0,3,1,2).contiguous().float()/255-mu)/sd
        z,_=pixels(v,img)
        for block in reader.blocks[:-1]:z=block(z)
        x,h,err=compute(reader,z,perm)
        assert t.equal(x[:,0],c['q'][offset:offset+len(x)].cuda())
        rows.append(x);diag.append(h);errors.append(err);offset+=len(x)
        if offset%4096==0 or offset==len(c['q']):print('CLS',offset,err.item(),flush=True)
    x=t.cat(rows);h=t.cat(diag).cpu().numpy();err=max(map(float,errors))
    print('error,diagnostics',err,h.mean(0),h.max(0),flush=True)
    assert h[:,:,2].max()<1e-6 and h[:,:,4].max()<1e-5 and err<.002
    lab=t.from_numpy(r['g']);y=lab[r['s']];g=c['g'].cuda()
    if k=='B':m=pv.rebuild(*c['W']);G=g
    else:D,T=c['N'].cuda();G=(100*(g@T.T)).softmax(1)
    res=[]
    for j,q in enumerate(x.unbind(1)):
        q=q.contiguous()
        Q=pv.query(m,q,601,30.) if k=='B' else (100*(q@D.T)).softmax(1)
        a=t.cat([metric.evaluate.batched_metrics((X@G.T).cpu(),y[64*i:64*i+len(X)],lab,0,100) for i,X in enumerate(Q.split(64))]).numpy()
        if j==0:np.testing.assert_array_equal(a,r[k][:,:2])
        print(j,a.astype(float).mean(0),flush=True);res.append(a)
    name='role_'+k.lower()+'capcls'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,h=h,err=err,perm=perm.cpu().numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,gpu=t.cuda.get_device_name(),caller=io.sha(Path(__file__).with_name(name+'.py')))
if __name__=='__main__':run('B')
