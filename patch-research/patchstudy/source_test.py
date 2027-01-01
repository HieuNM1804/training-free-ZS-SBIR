"""After ranking, separate exact source recognition from above-chance category hits."""
from direct_core import features,labels,post,evaluate,init,save,t,np,interval
from direct_gap import components
from gallery import paths
from scipy.stats import hypergeom
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import hashlib,time


def rank_all(j):
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    banks=[post(b.double(),T) for b in (H,B)]
    names,L,Y,pi=labels(j)
    ranks=t.empty((8,len(Y),len(L)),dtype=t.int16,device=T.device)
    assert len(L)<32767
    scores=[[] for i in range(8)]
    for s in range(0,len(Y),512):
        sl=slice(s,s+512)
        emb=[F[sl],Q[sl]]
        lex=[post(x.double(),T) for x in emb]
        for i in range(8):
            a=i&1
            b=(i>>1)&1
            z=lex[a]@banks[b].T if i&4 else emb[a]@(H,B)[b].T
            m=z[:,pi]
            order=m.argsort(dim=1,descending=True,stable=True)
            ranks[i,sl].scatter_(1,pi[order],t.arange(1,len(L)+1,dtype=t.int16,device=T.device).expand_as(order))
            scores[i].append(evaluate(m,L,Y[sl],j).cpu())
    print('ranked',j)
    return ranks,[t.cat(r).double().numpy() for r in scores],hashes


def decode(p):
    with Image.open(p) as im:x=np.asarray(im.convert('RGB')).copy()
    assert x.shape==(224,224,3)
    return x,hashlib.sha256(x.tobytes()).digest()


def audit(j,ranks):
    # Nothing in this function feeds back to rank_all.
    names,g,gl,q,y=paths('sketchy_'+j)
    src=[(p.parent.name,p.stem.rsplit('-',1)[0]) for p in q]
    files={(p.parent.name,p.stem):i for i,p in enumerate(g)}
    assert len(files)==len(g)
    missing=sum(x not in files for x in src)
    print('source match',len(src),missing,len(set(src)))
    assert missing==0
    own=np.array([files[x] for x in src])
    assert np.array_equal(gl.numpy()[own],y.numpy())
    device=ranks.device
    result=t.zeros((8,len(q),11),device=device,dtype=t.float64)
    counts=[]
    audit=[]
    ext=t.tensor([p.stem.startswith('ext_') for p in g],device=device)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for c,name in enumerate(names):
            gp=np.where(gl.numpy()==c)[0]
            qp=np.where(y.numpy()==c)[0]
            ids,inv=np.unique(own[qp],return_inverse=True)
            assert len(ids)==100
            local=np.searchsorted(gp,ids)
            data=list(pool.map(decode,[g[i] for i in gp]))
            x=t.tensor(np.stack([w[0] for w in data]),device=device)
            h=np.array([w[1] for w in data],dtype='V32')
            equal=t.tensor(h[local,None]==h[None,:],device=device)
            # Jensen lower bound by 16x16 block means. All MAEs <=10 survive.
            low=x.float().reshape(len(gp),14,16,14,16,3).mean((2,4)).flatten(1)
            lower=t.cdist(low[local],low,p=1)/low.shape[1]
            a,b=t.where(lower<=10.001)
            mae=t.full_like(lower,t.inf)
            for u,v in zip(a.split(128),b.split(128)):
                ix=t.as_tensor(local,device=device)[u]
                mae[u,v]=(x[ix].float()-x[v].float()).abs().mean((1,2,3))
            assert t.equal(equal,mae==0)
            audit.append([int((z.sum(1)>1).sum()) for z in (equal,mae<=5,mae<=10)])
            counts.append([len(gp),int(ext[gp].sum())])
            full=ranks[:,qp][:,:,gp]
            top=full<=200
            actual=full.gather(2,t.tensor(local[inv],device=device)[None,:,None].expand(8,-1,-1))[:,:,0]
            pos=1+(full[:,:,local]<actual[:,:,None]).sum(2)
            stat=[pos,100*(pos==1),100*(pos<=10),actual,100*(actual==1),100*(actual<=200),top.sum(2)]
            for z in [equal,mae<=5,mae<=10]:
                stat.append((top&~z[inv]).sum(2))
            stat.append((top&ext[gp]).sum(2))
            result[:,qp]=t.stack(stat,2).double()
            if (c+1)%5==0:print('audited',c+1)
    return result.cpu().numpy(),own,y.numpy(),dict(missing=missing,nsource=len(set(src)),
         same=np.sum(audit,0).tolist(),gallery=counts)


def ci_rows(a,y):
    return [interval(col,y) for col in a.T]


@t.inference_mode()
def run(j):
    start=time.monotonic()
    ranks,rows,hashes=rank_all(j)
    v,own,y,stats=audit(j,ranks)
    assert np.array_equal(v[:,:,6],np.stack([x[:,4] for x in rows]))
    n=ranks.size(2)
    g=np.array(stats['gallery'])[:,0]
    cut=hypergeom.ppf(.95,n,g,200)[y]
    stats['nquery']=len(y)
    stats['threshold']=[int(cut.min()),int(cut.max())]
    src,ix,c=np.unique(own,return_inverse=True,return_index=True)
    def by_source(x):
        return np.bincount(c,weights=x)/np.bincount(c)
    delta=v[0]-v[7]
    comp=components(v)
    o=dict(inputs=hashes,stats=stats,seconds=time.monotonic()-start,
           metrics=[x.mean(0).tolist() for x in rows],
           summary=[x.mean(0).tolist() for x in v],gap=ci_rows(delta,y),
           equal_source=[interval(by_source(x[:,1]),y[ix]) for x in v],
           equal_gap=interval(by_source(delta[:,1]),y[ix]),
           attribution=[ci_rows(z[:,:6],y) for z in comp],groups={},
           peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name(),workers=10)
    for key,u,b in [('FP',0,7),('P376',7,0)]:
        x=v[u]
        hit=x[:,6]
        mask=(hit>cut)&(v[b,:,6]==0)
        alt=mask&(x[:,9]>cut)
        d=dict(n=int(mask.sum()),unique=int(len(np.unique(own[mask]))),
               source_in_top=int((mask&(x[:,3]<=200)).sum()),
               direct_first=int((mask&(x[:,3]==1)).sum()),
               counts=[int((mask&(z>cut)).sum()) for z in x[:,6:].T],
               mean=x[mask].mean(0).tolist(),med=np.median(x[mask],0).tolist(),
               above=interval((alt[mask]*100.),y[mask]),
               rank100=[float(z[mask,1].mean()) for z in v])
        o['groups'][key]=d
    print(j,'r1',np.round(np.mean(v[:,:,1],1),3),o['gap'][1])
    print(j,stats['same'],[(k,r['n'],r['counts'],r['source_in_top']) for k,r in o['groups'].items()])
    save('source_test',j,o)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
