"""Paired-domain diagnosis on held-out extension photos. No change to the full benchmark."""
from routing_encode import KEYS
from direct_ablation import grade,earlier,deltas
from direct_core import t,np,save,interval,verified,init,labels
from direct_verify import replay
from fp_reflection import patch_ap
from gallery import paths
from pathlib import Path
import time


def measure_ext(s,L,Y):
    o=s.argsort(dim=1,descending=True,stable=True)
    hit=(L[o]==Y[:,None]).double()
    c=hit.cumsum(1)
    r=t.arange(1,len(L)+1,device=L.device)
    term=c*hit/r
    e=c[:,199]
    ap=term.sum(1)/c[:,-1]
    sub=term[:,:200].sum(1)/e.clamp_min(1)
    row=t.stack([100*ap,100*sub,c[:,99],e/2,100*(e==0),hit.argmax(1)+1,e],1)
    rank=t.empty_like(o,dtype=t.float32)
    rank.scatter_(1,o,r.float().expand_as(o))
    return row.cpu(),(1.-rank/(len(L)+1)).cpu()


def compare(ap,weight):
    # Within each image compare exactly the same two candidate patches under each policy.
    order=weight[:,2].argsort(dim=1,descending=True,stable=True)
    result={}
    for k in (49,12):
        idx=order[:,:k]
        v=ap.gather(1,idx)
        a,b=t.triu_indices(k,k,1,device=v.device)
        delta=v[:,a]-v[:,b]
        allowed=delta.abs()>1.e-8
        result['pairs_'+str(k)]=allowed.sum(1).cpu().numpy()
        for u,name in enumerate(('fixed','native','cos')):
            score=weight[:,u].gather(1,idx)
            right=50.+50.*(score[:,a]-score[:,b]).sign()*delta.sign()
            freq=(right*allowed).sum(1)/allowed.sum(1)
            result[name+'_'+str(k)]=freq.cpu().numpy()
        result['fixed_gain_'+str(k)]=result['fixed_'+str(k)]-result['native_'+str(k)]
    return result


def compare_sources(stats,sketch_to_photo,classes,ns):
    # Do not give extra weight to sources with more drawings. Average within a source first.
    loc=sketch_to_photo
    def avg(x,mask):
        den=np.bincount(loc[mask],minlength=ns)
        total=np.bincount(loc[mask],weights=x[mask],minlength=ns)
        return total/np.maximum(den,1),den>0
    y=classes
    out={}
    fp=stats['fp']
    match=abs(fp[:-ns]-fp[-ns:][loc])<=5
    for name,cond in [('all',np.ones(len(loc),bool)),('same_ap_within5',match)]:
        z={}
        for k,d in stats.items():
            sketch=d[:-ns]
            photo=d[-ns:]
            sel=cond&np.isfinite(sketch)&np.isfinite(photo[loc])
            a,ok=avg(sketch,sel)
            assert ok.any()
            z[k]=dict(n_source=int(ok.sum()),classes=int(len(np.unique(y[ok]))),n_sketch=int(sel.sum()),
                  sketch=float(a[ok].mean()),photo=float(photo[ok].mean()),delta=interval(a[ok]-photo[ok],y[ok]))
        out[name]=z
    return out


@t.inference_mode()
def run(j):
    start=time.monotonic()
    names,g,gl,q,y=paths('sketchy_'+j)
    files={'routing_sketch'+j+'.npz':'routing_encode','routing_source'+j+'.npz':'routing_encode',
           'photo'+j+'.npy':'gallery_fp','ce_tokens'+j+'.npy':'ce_tokens'}
    sha={k:verified((k,v)) for k,v in files.items()}
    enc=earlier(j,sha,'routing_encode')
    prev=earlier(j,sha,'coalition_grade')
    sk,src=(np.load(k) for k in list(files)[:2])
    assert list(KEYS)==enc['keys']
    # Non-ext also includes RGB images that were never a drawing reference.
    # Select the actual source IDs here in the evaluator after independent encoding.
    pool=np.array([i for i,v in enumerate(g) if not v.stem.startswith('ext_')])
    keys={(v.parent.name,v.stem.rsplit('-',1)[0]) for v in q}
    which=np.array([i for i,a in enumerate(pool) if (g[a].parent.name,g[a].stem) in keys])
    source=pool[which]
    ns=len(source)
    print(j,'non_ext',len(pool),'paired',ns,flush=True)
    assert len(src['p'])==len(pool) and ns==len(names)*100 and len(sk['p'])==len(q)
    h=t.tensor(np.load('photo'+j+'.npy').T.copy(),device='cuda')
    old=t.tensor(np.load('ce_tokens'+j+'.npy'),device='cuda')
    codes,p,w=[t.tensor(np.concatenate([sk[k],src[k][which]]),device=h.device) for k in ('c','p','w')]
    assert float((codes[:len(q),0]-old[:,0]).abs().max())<2.e-4
    assert float((codes[-ns:,0]-h[source]).abs().max())<2.e-4
    codes[:len(q),0]=old[:,0]
    codes[-ns:,0]=h[source]
    scores={k:codes[:,i].contiguous()@h.T for i,k in enumerate(KEYS)}
    print(j,'fixed independent rows',codes.shape,ns,flush=True)
    _,L,Y,pi=labels(j)
    ix=t.tensor([v.stem.startswith('ext_') for v in g],device=h.device)
    ext=pi[ix[pi]]
    S=t.cat([Y,gl.cuda()[source]])
    G=gl.cuda()[ext]
    assert (t.bincount(G)>0).all()
    print(j,'extension',len(ext),'smallest class',int(t.bincount(G).min()),flush=True)
    rows,ranks,stats={}, {}, {}
    for k,v in scores.items():
        pieces=[measure_ext(a[:,ext],G,b) for a,b in zip(v.split(384),S.split(384))]
        rows[k],ranks[k]=[t.cat(items) for items in zip(*pieces)]
        stats[k]=rows[k][:,int(j)-1].numpy()
    audit=replay(j,rows,ranks,G,S)
    del ranks,rows
    print(j,'held out KD checked',flush=True)
    ap,more=patch_ap(j,t.cat([codes[:,:1],p],1),h[ext],G,S,t.arange(len(ext),device=h.device))
    stats.update(compare(ap,w))
    for k,m in [('fp_minus_uniform','uniform'),('fp_minus_native','native_q'),('fp_minus_one','fp_one')]:
        stats[k]=stats['fp']-stats[m]
    stats['best_single']=ap.max(1).values.cpu().numpy()
    stats['best_minus_fp']=stats['best_single']-stats['fp']
    stats['best_minus_first']=stats['best_single']-stats['fp_one']
    files={(g[a].parent.name,g[a].stem):i for i,a in enumerate(source)}
    loc=np.array([files[(v.parent.name,v.stem.rsplit('-',1)[0])] for v in q])
    classes=gl.numpy()[source]
    assert np.array_equal(classes[loc],y.numpy()) and (np.bincount(classes)==100).all() and np.bincount(loc).min()>0
    audit_groups=compare_sources(stats,loc,classes,ns)
    for k in audit_groups:print(j,k,{a:round(b['delta'][0],3) for a,b in audit_groups[k].items()},flush=True)
    # Full KD-SBIR table uses drawings only, with all original candidate rows.
    selected={k:v[:len(q)].contiguous() for k,v in scores.items()}
    rows,ranks,main,maps,L,Y=grade(j,selected)
    assert abs(np.subtract(main['fp'],prev['metrics']['fp'])).max()<1.e-7
    diff={k:deltas(z-maps['fp'],Y.cpu().numpy()) for k,z in maps.items() if k!='fp'}
    kd=replay(j,rows,ranks,L,Y)
    save('routing_grade',j,dict(metrics=main,kd=kd,vs_fp=diff,inputs=sha,
          extension_diagnostic=dict(encoded_non_ext=len(pool),rows=len(ext),min_class=int(t.bincount(G).min()),sources=ns,
          sketch=len(q),paired=audit_groups,kd=audit,patch_kd=more),seed=42,workers=len(KEYS),
          seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
