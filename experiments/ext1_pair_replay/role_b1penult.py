"""Separate direct and attention effects of the penultimate CLS MLP write."""
from pathlib import Path
import hashlib
from .role_b1inverse import io,t,np,nt,pv,ec,metric,normalize
from . import role_b1inverse as inv,role_writebind as wb


def record(block,z):
    a,b = [],[]
    h = block.attn.register_forward_hook(lambda _,x,y:a.append(y[0]))
    g = block.ln_2.register_forward_pre_hook(lambda _,x:b.append(x[0]))
    try:
        y = block(z)
    finally:
        h.remove()
        g.remove()
    assert len(a)==len(b)==1
    assert t.equal(z+a[0],b[0])
    return y,b[0],a[0]


def four(z,layer,last):
    stock,pre,_ = record(layer,z)
    omit = stock.clone()
    omit[0] = pre[0]
    data = (omit,stock)
    rows = [record(last,v) for v in data]
    outputs = []
    for i in (0,1):
        for j in (0,1):
            h = data[i]+rows[j][2]
            y = h+last.mlp(last.ln_2(h))
            if i==j:
                assert t.equal(y,rows[j][0])
            outputs.append(y[0])
    return outputs,[pre[0],stock[0]]


@t.inference_mode()
def run(path=__file__,role=0):
    reader = wb.setup()
    vision = reader.visual
    assert not any(p.requires_grad for p in vision.parameters())
    ref,c = nt.cached()
    start = 0
    output = []
    def project(u):
        return normalize(vision.ln_post(u)@vision.proj,dim=-1)
    for z in wb.image_states(reader,io.paths()[0]):
        out,local = four(z,*reader.blocks[-2:])
        y = t.stack([project(h) for h in out+local])
        assert t.equal(y[3],c['q'][start:start+y.size(1)].cuda())
        start += y.size(1)
        output.append(y.cpu())
        if start%4096==0 or start==len(c['q']):
            print('verified',start,flush=True)
    joined = t.cat(output,1)
    assert joined.shape==(6,14179,512)
    digest = hashlib.sha256(joined.numpy().tobytes()).hexdigest()
    print('features',digest,flush=True)
    q,g,W = joined.cuda(),c['g'].cuda(),c['W'].cuda()
    model = pv.rebuild(*c['W'])
    if role==1:
        g = (100*(g@W[1].T)).softmax(1)
    values,errors,top = [],[],[]
    for j,x in enumerate(q):
        if role==0:
            top.append(inv.source(model,x).argmax(1))
            if j>=4:
                continue
            vec = pv.query(model,x,601,30.)
        else:
            logits = 100*(x@W[0].T)
            top.append(logits.argmax(1))
            if j>=4:
                continue
            vec = logits.softmax(1)
        mat = t.cat([(b@g.T).cpu() for b in vec.split(64)])
        assert mat.isfinite().all() and -1<=mat.amin()<=mat.amax()<=1
        v,err = ec.assess(((l,mat[l:l+64]) for l in range(0,len(mat),64)))
        del mat
        values.append(v.astype('float32'))
        errors.append(err)
        print(role,j,v.astype(float).mean(0),err,flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),role=role,values=values,errors=errors,
        top=t.stack(top).cpu().short().numpy(),digest=digest,src=ref['s'],g=ref['g'],
        nt=io.sha(nt.__file__),inv=io.sha(inv.__file__),pv=io.sha(pv.__file__),ec=io.sha(ec.__file__),
        wb=io.sha(wb.__file__),evaluator=io.sha(metric.evaluate.__file__),body=io.sha(__file__),
        code=io.sha(path),ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),
        cache=ref['cache'],gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
