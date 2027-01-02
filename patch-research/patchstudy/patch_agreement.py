"""Pick a single sketch location by alignment of the MLP update with its recipient."""
import time,hashlib
import torch.nn.functional as F
from direct_core import features,labels,t,np,interval
from fp_reflect_encode import paths,Images,tokens,data
from shared_rival_limit import reference
from pair_language import shots,grade,earlier,deltas,record,main
from patch_write import PERM
from fp_reflection import patch_ap

KEYS=('local','full','shuffled','norm','near')


def select(m,rgb):
    x=m.begin(rgb)
    for block in m.L[:10]:
        x=block(x)
    block=m.L[10]
    u=x+block.attention(block.ln_1(x))
    d=block.mlp(block.ln_2(u))
    pre=m.message(m.read(u)[1])
    a,v=m.read(u+d)
    endpoint=m.message(v)
    fp=m.message(m.pool(a,v))
    # A projected write, with no constant offset from the recipient or the LN biases.
    # The LN scale at each position is a positive scalar, so it drops out of cosine.
    def center(z):
        return z-z.mean(-1,keepdim=True)
    w=center(d[1:].transpose(0,1).double())*m.L[11].ln_1.weight.double()
    val=F.linear(w,m.wv.double())
    full=(center(F.linear(val,m.W.double()))*m.v.ln_post.weight.double())@m.v.proj.double()
    local=full-full.mean(1,keepdim=True)
    def align(z):
        return (pre.double()*F.normalize(z,dim=-1)).sum(-1)
    s=t.stack([align(local),align(full),align(local[:,PERM]),local.norm(dim=-1),
               (endpoint*fp[:,None]).sum(-1)],1)
    return t.cat([fp[:,None],endpoint],1),s.argmax(2),s


def verify(j,m,ref,ids,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def raw(ds,ix):
        a=Images([ds[k] for k in ix])
        return t.stack([a[i] for i in range(len(ix))]).cuda()
    def calc(a,b):
        z,p,_=select(m,raw(q,a))
        h=tokens(m,raw(g,b))[:,0]
        return z[t.arange(len(a),device=z.device)[:,None],p+1]@h.T,p
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    r=t.stack([ref[k][iq] for k in KEYS],1)
    high=r.argmax(2).flatten().tolist()
    k=len(high)
    single=[calc([i],[h]) for i,h in zip(iq,ig)]
    a=t.cat([row[0] for row in single])[:,:,0]
    b,p=calc(iq,ig)
    c,pc=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d,pd=calc(iq,high+ig)
    e,pe=calc(iq[::-1]+iq,ig)
    assert all(t.equal(p,k) for k in (ids[iq],t.cat([v[1] for v in single]),
               pc[:n].flip(0),pd,pe[n:],pe[:n].flip(0))) and t.equal(p[:3],pc[n:])
    diffs=[a-b.diagonal(dim1=0,dim2=2).T,b-r[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
        b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-r[:,:,high+ig],
        b-e[n:],b-e[:n].flip(0)]
    err=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in diffs]).amax(0)
    assert float(err.max())<2.e-4
    hits=r.amax(2)>r[:,:,ig].diagonal(dim1=0,dim2=2).T
    return dict(max_abs=dict(zip(KEYS,err.tolist())),pairs=n,tol=2.e-4,all_choices_identical=True,
                higher=hits.sum(0).tolist())


def report(ids,ap,maps,y,mask):
    target=ap[mask]
    choose=ids[mask]
    cl=y[mask]
    a={k:v[mask] for k,v in maps.items()}
    v=a['local']
    gains={k:interval(v[:,0]-z[:,0],cl) for k,z in a.items() if k!='local'}
    # Equal shares at ties spanning rank three.
    row=np.arange(len(cl))
    rates={}
    for col,k in enumerate(KEYS):
        selected=target[row,choose[:,col]]
        gt=(target>selected[:,None]+1.e-8).sum(1)
        eq=(abs(target-selected[:,None])<=1.e-8).sum(1)
        rates[k]=interval(100*np.clip((3-gt)/eq,0,1),cl)
    joint=interval(np.maximum(v[:,0]-a['fp'][:,0],0),cl)
    return dict(n=len(cl),classes=len(np.unique(cl)),top3=rates,paired_ap=gains,
                oracle_fp_or_local_gain=joint,mean_ap={k:float(z[:,0].mean()) for k,z in a.items()})


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'patch_write')
    T=T.double()
    scores=reference(f,Q,None,h,B,T)
    check=shots(j,m,reference,scores,T)
    _,_,_,qs,_=paths('sketchy_'+j)
    digest=hashlib.sha256()
    n=0
    vectors=[]
    choices=[]
    error=t.zeros((),device=f.device)
    for raw in data.threaded_batches(Images(qs),96,10,True):
        digest.update(raw.numpy())
        z,p,_=select(m,raw.cuda(non_blocking=True))
        e=n+len(raw)
        error=t.maximum(error,(z-V[n:e].cuda(non_blocking=True)).abs().amax())
        vectors.append(z)
        choices.append(p)
        n=e
    assert n==len(qs) and digest.hexdigest()==old['check']['rgb'] and float(error)<2.e-4
    check.update(max_fp_vectors=float(error),rgb=digest.hexdigest())
    ids=t.cat(choices)
    z=t.cat(vectors)
    row=t.arange(n,device=z.device)
    for k,p in zip(KEYS,ids.T):
        scores[k]=z[row,p+1]@h.T
    check['selector']=verify(j,m,scores,ids)
    print(j,check['selector'],flush=True)
    _,L,Y,pi=labels(j)
    rows,ranks,metrics,maps,_,_=grade(j,scores)
    for k in ('fp','p376'):
        assert abs(np.subtract(metrics[k],old['metrics'][k])).max()<1.e-6
    scores.clear()
    ap,kd=patch_ap(j,z,h,L,Y,pi)
    y=Y.cpu().numpy()
    fp=maps['fp'][:,0]<50
    p=maps['p376'][:,0]<50
    i=ids.cpu().numpy()
    a=ap.cpu().numpy()
    diffs={k:float(abs(a[np.arange(n),i[:,col]]-maps[k][:,0]).mean()) for col,k in enumerate(KEYS)}
    assert max(diffs.values())<.002,diffs
    result={k:report(i,a,maps,y,mask) for k,mask in [('all',y>=0),('both_under50',fp&p),
                  ('only_fp_under50',fp&~p),('only_p376_under50',~fp&p)]}
    print(j,'top3',result['all']['top3'],'oracle',result['all']['oracle_fp_or_local_gain'],flush=True)
    record('patch_agreement',j,sha,check,metrics,rows,ranks,L,Y,start,diagnostic_only=result,
           vs_fp={k:deltas(v-maps['fp'],y) for k,v in maps.items() if k!='fp'},
           vs_p376=deltas(maps['local']-maps['p376'],y),ap_mean_abs=diffs,patch_kd=kd,
           permutation=PERM,loader_workers=10,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
