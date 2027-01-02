"""Original CLIP input only. Keep all values, keys and sets of FP attention weights fixed."""
import hashlib,time
from pathlib import Path
from fp_reflect_encode import Readouts,tokens,load,paths,Images,data
from direct_core import init,save,verified,t,np
from gallery import C
import torch.nn.functional as F


def choose(v,a):
    # No orientation or location tie-break between equally preferred destinations.
    top=v.amax(1)
    valid=(top>0)&((v==top[:,None]).sum(1)==1)
    return t.where(valid,v.argmax(1),a)


def shuffle_table(device):
    rng=np.random.default_rng(42)
    index=np.arange(49)
    table=[]
    for a in index:
        alt=index[index!=a]
        row=index.copy()
        row[alt]=rng.permutation(alt)
        table.append(row)
    return t.tensor(np.array(table),device=device)


def alternatives(m,rgb):
    x=m.stem(rgb)
    alpha,v=m.read(x)
    z=m.L[11].ln_1(x[1:]).transpose(0,1)
    n=len(x[0])
    r=t.arange(n,device=rgb.device)
    a=alpha.sum(1).argmax(1)
    att=m.L[11].attn
    q,k,_=F.linear(z,att.in_proj_weight,att.in_proj_bias).view(n,49,3,12,64).permute(2,0,3,1,4).unbind(0)
    # A query casts a vote for which of the two positions to prioritize.
    edges=q@k.transpose(-1,-2)
    src=edges.gather(-1,a[:,None,None,None].expand(-1,12,49,1))
    vote=(edges-src).sign().sum(1)
    ends=vote[r,a]+vote.diagonal(dim1=1,dim2=2)
    peer=vote.sum(1)-ends
    assert (peer[r,a]==0).all() and peer.abs().max()<=47*12
    perm=shuffle_table(rgb.device)[a]
    picks=t.stack([a,choose(peer,a),choose(peer.gather(1,perm),a),choose(ends,a)],1)
    # Swapping weight columns i,j changes the sum by (a_i-a_j)(v_j-v_i) per head.
    h=alpha.transpose(1,2)
    v4=v.reshape(n,49,12,64)
    delta=(h[r,a,None]-h).unsqueeze(-1)*(v4-v4[r,a,None])
    base=m.pool(alpha,v)
    codes=m.message(base[:,None]+delta.flatten(2))
    return codes,picks,peer,ends,h.sum(2),alpha,v


def exact(m,c,p,w,v):
    r=t.arange(len(c),device=v.device)
    ix=t.arange(49,device=v.device)[None].expand(len(c),-1).clone()
    a=p[:,0]
    j=t.where(a==p[:,1],(a+13)%49,p[:,1])
    ix[r,j],ix[r,a]=a,j
    swapped=w.gather(2,ix[:,None].expand(-1,12,-1))
    assert t.equal(w.sort(2).values,swapped.sort(2).values)
    direct=m.message(m.pool(swapped,v))
    result=float((direct-c[r,j]).abs().max())
    assert result<2.e-5,result
    return result


def run(j,m):
    start=time.monotonic()
    _,_,_,q,_=paths('sketchy_'+j)
    src='ce_tokens'+j+'.npy'
    sha=verified((src,'ce_tokens'))
    ref=np.load(src,mmap_mode='r')
    path=Path('coalition'+j+'.npz')
    assert not path.exists()
    rows=[]
    errs=[]
    seen=0
    rgbhash=hashlib.sha256()
    for rgb in data.threaded_batches(Images(q),96,10,True):
        rgbhash.update(rgb.numpy())
        codes,p,peer,ends,mass,w,v=alternatives(m,rgb.cuda(non_blocking=True))
        direct=exact(m,codes,p,w,v)
        fp=codes[t.arange(len(p),device=v.device),p[:,0]].cpu().numpy()
        err=float(np.abs(fp-ref[seen:seen+len(fp),0]).max())
        assert err<2.e-4,err
        errs.append((direct,err))
        rows.append([b.cpu() for b in (codes,p,peer.short(),ends.short(),mass)])
        seen+=len(rgb)
        if seen%3840==0:print(j,seen,flush=True)
    assert seen==len(q) and rgbhash.hexdigest() in Path('ce_tokens.log').read_text()
    arrays={k:t.cat(v).numpy() for k,v in zip(('codes','picks','peer','ends','mass'),zip(*rows))}
    np.savez(path,**arrays)
    with path.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
    print(j,'locked',digest,flush=True)
    save('coalition_encode',j,dict(original_pixels=True,n=seen,seed=42,rgb=rgbhash.hexdigest(),
         inputs={src:sha},checkpoint=C['checkpoint'],sha=digest,keys=['fp','peer','shuffled','ends'],
         max_error=np.max(errs,axis=0).tolist(),seconds=time.monotonic()-start,
         workers=10,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Readouts(load())
        for j in '12':run(j,m)
    print('DONE')
