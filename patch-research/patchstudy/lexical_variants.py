"""Independent image encoding into public object concepts and spelling controls."""
from direct_core import features,labels,post,evaluate,init,save,t,np,interval,independent
from second_order import compare
from direct_word_matches import pairs
from arrange_grade import gather
from ce_bank import IDBITS
from visual import Transformer,LayerNorm
from gallery import C
from scipy.stats import hypergeom
from torch.nn.functional import normalize
from pathlib import Path
import hashlib,base64,json,os

SHA='e1ffd9b63eb98a863e5a3c06fced2bad320a56208d6a55cbab9f8768d9b39009'


def objects():
    ids=Path('things_ids.json').read_bytes()
    assert hashlib.sha256(ids).hexdigest()==SHA
    raw=json.loads(ids)
    ck=Path(os.environ['FP_CLIP'])
    with ck.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==C['checkpoint']
    w=t.jit.load(str(ck),map_location='cpu').state_dict()
    seq=raw['tokens']
    m=max(map(len,seq))
    mask=t.full((m,m),-t.inf).triu_(1)
    enc=Transformer(512,12,8,mask)
    enc.load_state_dict({k[12:]:v for k,v in w.items() if k.startswith('transformer.')})
    ln=LayerNorm(512)
    ln.load_state_dict({k[9:]:v for k,v in w.items() if k.startswith('ln_final.')})
    enc=enc.cuda().eval().requires_grad_(False)
    ln=ln.cuda().eval().requires_grad_(False)
    word,pos,proj=[w[k].float().cuda() for k in ('token_embedding.weight','positional_embedding','text_projection')]
    codes=t.tensor([x+[0]*(m-len(x)) for x in seq],device='cuda')
    z=[]
    for x in codes.split(128):
        a=enc((word[x]+pos[:m]).transpose(0,1)).transpose(0,1)
        z.append(normalize(ln(a)[t.arange(len(x),device=x.device),x.argmax(1)]@proj))
    T=t.cat(z)
    vocab=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8)))
    v={int(k):i for i,k in enumerate(vocab)}
    overlap=[(i,v[x[5]]) for i,x in enumerate(seq) if len(x)==8 and x[5] in v]
    u,b=np.array(overlap).T
    replay=float((T[u]-t.tensor(np.load('t_ce.npy')[b],device=T.device)).abs().max())
    assert replay<1e-4
    groups=raw['groups']
    main=t.tensor([x[0] for x in groups],device=T.device)
    idx=t.tensor(sum(groups,[]),device=T.device)
    sizes=t.tensor(list(map(len,groups)),device=T.device)
    row=t.arange(len(groups),device=T.device).repeat_interleave(sizes)
    other=t.ones_like(idx,dtype=t.bool)
    other[sizes.cumsum(0)-sizes]=False
    perm=t.tensor(np.random.default_rng(42).permutation(int(other.sum())),device=T.device)
    shuffled=idx.clone()
    shuffled[other]=idx[other][perm]
    assert t.equal(idx.sort().values,shuffled.sort().values)
    slots=t.arange(len(idx),device=T.device)-(sizes.cumsum(0)-sizes)[row]
    padded=t.full((len(groups),int(sizes.max())),len(idx),device=T.device,dtype=t.long)
    padded[row,slots]=t.arange(len(idx),device=T.device)
    meta=dict(sha=SHA,source=raw['source'],bpe=raw['bpe'],skipped=raw['skipped'],words=len(T),groups=len(groups),
              unique_main=len(main.unique()),slots=len(idx),num_variants=int((sizes>1).sum()),max_size=int(sizes.max()),
              common=len(u),check=replay,first=int((idx[other]==shuffled[other]).sum()))
    print(meta)
    return T.double(),(main,idx,sizes[row].double(),shuffled,padded),meta


def read(x,T,index):
    main,idx,size,shuffled,pad=index
    a=90*x.double()@T.T
    def weights(ids):return (a[:,ids]-size.log()).softmax(1)
    def collapse(w):
        return t.nn.functional.pad(w,(0,1))[:,pad].sum(2)
    w=weights(idx)
    return dict(test=collapse(w),primary=a[:,main].softmax(1),unique_main=a[:,main.unique()].softmax(1),
                spelling=a.softmax(1),slots=a[:,idx].softmax(1),same=w,scaled=w*size.sqrt(),
                shuffled=collapse(weights(shuffled)))


def boundary(x,y):
    side,valid,gap,d=x.transpose(2,0,1)
    good=(valid>0)&(gap<=.01)
    classes,inv=np.unique(y,return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(classes),np.ones(len(classes))/len(classes),10000)
    w=np.vstack([np.ones(len(classes)),w])
    n=[]
    votes=[]
    for v in (0,1):
        z=good&(side==v)
        count=np.bincount(inv,weights=z.sum(1))
        scores=np.bincount(inv,weights=(z*(50+50*(2*v-1)*np.sign(d))).sum(1))
        assert (w@count>0).all()
        votes.append((w@scores)/(w@count))
        n.append(int(z.sum()))
    avg=sum(votes)/2
    return dict(n=n,value=[avg[0],*np.quantile(avg[1:],[.025,.975]).tolist()])


@t.inference_mode()
def run(j,T,index,meta):
    F,H,Q,B,U,V,hashes=features(j)
    U=U.double()
    names,L,Y,pi=labels(j)
    check=independent(lambda q,b:read(q,T,index)['test']@read(b,T,index)['test'].T,Q,B)
    assert max(check['max_abs'])<1e-9
    bank=post(B.double(),U)
    photo={}
    for x in B.split(512):
        for k,z in read(x,T,index).items():
            photo.setdefault(k,[]).append(z)
    photo={k:t.cat(v) for k,v in photo.items()}
    assert (photo['test'].sum(1)-1).abs().max()<1e-10
    rows={}
    hold=[]
    cross=[]
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        query=read(Q[sl],T,index)
        scores={k:v@photo[k].T for k,v in query.items()}
        scores.update(fp=F[sl]@H.T,p376=post(Q[sl].double(),U)@bank.T)
        for k,s in scores.items():
            rows.setdefault(k,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
        z=scores['test'][:,pi]
        ix=pairs(z,L,Y[sl])[:,0]
        def earlier(x):
            y=gather(x,ix[:,None])[:,0]
            return y[:,:,0]-y[:,:,1]
        share=1-scores['same'][:,pi]/z
        assert share.min()>-1e-10
        hold.append(t.stack([ix[...,2],ix[...,3],earlier(z.log()),earlier(share)],2).cpu())
        order=z.argsort(dim=1,descending=True,stable=True)[:,:200]
        cross.append(share.gather(1,order).mean(1))
    a={k:t.cat(z).double().numpy() for k,z in rows.items()}
    y=Y.cpu().numpy()
    out=compare(a,y)
    t0=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    A=(a['p376'][:,4]==0)&(a['fp'][:,4]>t0)
    C=(a['fp'][:,4]==0)&(a['p376'][:,4]>t0)
    out['groups']={k:[int(((z[:,4]>t0)&p).sum()) for p in (A,C)] for k,z in a.items()}
    out['macro']={}
    for k in ('primary','spelling','p376','shuffled','scaled'):
        d=a['test'][:,0]-a[k][:,0]
        mean=np.bincount(y,weights=d)/np.bincount(y)
        leave=(d.sum()-np.bincount(y,weights=d))/(len(y)-np.bincount(y))
        out['macro'][k]=[float(mean.mean()),int((mean>0).sum()),float(leave.min()),float(leave.max())]
    out.update(inputs=hashes,bank=meta,independent=check,device=t.cuda.get_device_name(),
               peak=t.cuda.max_memory_allocated(),boundary=boundary(t.cat(hold).numpy(),y),
               cross=float(t.cat(cross).mean()))
    print(j,{k:round(z[0],3) for k,z in out['metrics'].items()},out['boundary'],out['cross'])
    save('lexical_variants',j,out)


if __name__=='__main__':
    init()
    with t.inference_mode():
        table,index,meta=objects()
        for j in '12':run(j,table,index,meta)
    print('DONE')
