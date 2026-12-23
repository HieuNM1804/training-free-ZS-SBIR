"""Simultaneous address exclusion at CLS, adapted from https://aclanthology.org/P19-1282/."""
from .role_b1inverse import source
import os
from pathlib import Path
from .role_b1trace import io,nt,t,np,wb,normalize
from .role_b1inverse import pv,metric
from .role_bindingdepth import pixels
import torch.nn.functional as F

def compute(reader,z):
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
    # Removing position i changes the weighted sum by mass * a_i * (mean - v_i) / (1-a_i).
    cond=l[:,:,1:].double().softmax(-1)
    vals=w[:,:,1:].double()
    mean=cond.unsqueeze(-2)@vals
    odds=cond/(1-cond)
    adj=(mass.double()*odds).unsqueeze(-1)*(mean-vals)
    delta=F.linear(adj.transpose(1,2).flatten(2).float(),out.weight)
    r=raw[:,None]+delta
    new=read(r+last.mlp(last.ln_2(r)))
    return read(final),new,err

@t.inference_mode()
def run(k):
    reader=wb.setup();v=reader.visual;r,c=nt.cached();t.set_num_threads(2)
    assert not any(p.requires_grad for p in v.parameters())
    mu,sd=[t.tensor(a,device='cuda')[:,None,None] for a in (io.CLIP_MEAN,io.CLIP_STD)]
    g=c['g'].cuda()
    if k=='B':
        m=pv.rebuild(*c['W']);G=g
        def logits(q):return source(m,q)
        def encode(p):return normalize(p@m.output_atoms,dim=1).float()
    else:
        D,T=c['N'].cuda();G=(100*(g@T.T)).softmax(1)
        def logits(q):return 100*(q@D.T)
        def encode(p):return p
    rows=[];diag=[];errors=[];offset=0
    for rgb in io.threaded_batches(io.Pixels(io.CACHE/'pixels',io.paths()[0]),64,2,True):
        img=(rgb.cuda().permute(0,3,1,2).contiguous().float()/255-mu)/sd
        z,_=pixels(v,img)
        for block in reader.blocks[:-1]:z=block(z)
        x,new,err=compute(reader,z)
        assert t.equal(x,c['q'][offset:offset+len(x)].cuda())
        l=logits(x);base=l.log_softmax(1)
        lo=logits(new.flatten(0,1)).log_softmax(1).reshape(len(x),49,-1).amin(1).minimum(base)
        post=lo.softmax(1)
        ids=l.argsort(dim=1,descending=True,stable=True)
        sham=t.empty_like(post).scatter_(1,ids,post.sort(dim=1,descending=True).values)
        diag.append((base-lo).gather(1,ids[:,:33]).cpu())
        rows.append(t.stack([encode(post),encode(sham)],1).cpu());errors.append(err);offset+=len(x)
        if offset%4096==0 or offset==len(c['q']):print('CLS',offset,err.item(),flush=True)
    H=t.cat(diag).numpy();err=max(map(float,errors));assert err<.002 and np.isfinite(H).all()
    del new,post,sham,base,lo,ids,l
    t.cuda.empty_cache()
    original=pv.query(m,c['q'].cuda(),601,30.).cpu() if k=='B' else t.cat([logits(q.cuda()).softmax(1).cpu() for q in c['q'].split(512)])
    lab=t.from_numpy(r['g']);y=lab[r['s']];res=[]
    for j,Q in enumerate([original,*t.cat(rows).unbind(1)]):
        Q=Q.contiguous();assert t.isfinite(Q).all()
        a=t.cat([metric.evaluate.batched_metrics((X.cuda()@G.T).cpu(),y[64*i:64*i+len(X)],lab,0,100) for i,X in enumerate(Q.split(64))]).numpy()
        if j==0:np.testing.assert_array_equal(a,r[k][:,:2])
        print(j,a.astype(float).mean(0),flush=True);res.append(a)
    name='role_'+k.lower()+'minstream'
    np.savez_compressed(io.OUT/(name+'.npz'),a=res,h=H,err=err,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,gpu=t.cuda.get_device_name(),caller=io.sha(Path(__file__).with_name(name+'.py')))
if __name__=='__main__':run('B')
