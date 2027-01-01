"""Is a name that transfers across depiction prompts reliable on an actual image pair?"""
from template_retention_bank import words
from direct_core import features,post,labels,independent,init,save,t,np,verified,interval
from core_competition import core
from direct_word_matches import pairs
from word_sensitivity import study
from second_order import compare
from ranking_depth import measure,original
from scipy.stats import hypergeom


def tilt(p,w):
    r=p*w
    return r/r.sum(1,keepdim=True)


def crossings(matches,query,p,y,ids,weights):
    # The convention in word_sensitivity.study is to prefer the SMALLER column.
    # Negate all criteria to implement preference for larger retention.
    key=list(weights)
    table=-t.stack(list(weights.values()),1).cpu().numpy()
    ix=t.cat(matches)
    best=[]
    lg=[]
    for i in range(0,len(query),64):
        idx=ix[i:i+64,:,:,:2]
        joint=query[i:i+64,None,None,None,:]*p[idx]
        best.append(joint.argmax(-1))
        ls=joint.sum(-1).log()
        lg.append(ls[...,0]-ls[...,1])
    gap=t.cat(lg)
    assert float(gap.min())>=-1e-10
    result=study(ix.cpu().numpy(),t.cat(best).cpu().numpy(),gap.cpu().numpy(),
                 y,dict(keys=key),ids,table)
    for k,d in result.items():
        # Do not report the negated lookup for diagnostic examples.
        del d['frequent_wrong'],d['frequent_right']
        print(k,d['n'],{x:round(v[0],2) for x,v in d['per_boundary'].items()})
    return result


def report(j,names,rows,L,Y,check,hashes):
    out={k:t.cat(z).numpy() for k,z in rows.items()}
    a={k:v[:,[int(j)-1,int(j)+1,4,5,11]] for k,v in out.items()}
    for v in a.values():
        assert np.max(abs(v[:,4]-np.rint(v[:,4])))<1e-9
        v[:,4]=np.rint(v[:,4])
    y=Y.cpu().numpy()
    th=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    hi=(a['fp'][:,4]>th)&(a['p376'][:,4]==0)
    lo=(a['p376'][:,4]>th)&(a['fp'][:,4]==0)
    assert [int(hi.sum()),int(lo.sum())]==([217,51] if j=='1' else [161,91])
    z=compare(a,y)
    z['groups']={k:[int(((v[:,4]>th)&m).sum()) for m in (hi,lo)] for k,v in a.items()}
    z['depth']={k:[interval((out['test']-v)[:,i],y) for i in [0,1,8,9]] for k,v in out.items() if k!='test'}
    z['classes']={n:{k:float(v[y==c,0].mean()) for k,v in a.items()} for c,n in enumerate(names)}
    z.update(inputs=hashes,check=check,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    return z


@t.inference_mode()
def run(j):
    F,H,Q,B,U,V,hashes=features(j)
    sha=verified(('template_retention.npz','template_retention_bank'))
    hashes['template_retention.npz']=sha
    with np.load('template_retention.npz') as d:
        weights={k:t.tensor(d[k],device='cuda',dtype=t.float64) for k in d.files}
    T=U.double()
    P=weights.pop('P')
    ids,mask=core(T.device)
    assert np.array_equal(ids,words())
    weights['C']=mask.double()
    w=weights['test']
    def score(q,b):
        return post(q.double(),T)@tilt(post(b.double(),T),w).T
    check=independent(score,Q,B)
    assert max(check['max_abs'])<1e-10
    p=post(B.double(),T)
    q=post(Q.double(),T)
    b=p@w
    names,L,Y,pi=labels(j)
    rows={}
    matches=[]
    ranks=[]
    for key in ('fp','p376','test','cut','divide','same','inside','cos','random','prompt','C'):
        if key=='prompt':r=post(B.double(),P)
        elif key in ('fp','p376','divide'):r=p
        elif key=='cut':r=p*w
        else:r=tilt(p,weights[key])
        for i in range(0,len(Q),512):
            sl=slice(i,i+512)
            s=F[sl]@H.T if key=='fp' else q[sl]@r.T
            if key=='divide':s=s/b
            if key=='p376':
                ix=pairs(s[:,pi],L,Y[sl])
                ix[:,:,:,:2]=pi[ix[:,:,:,:2]]
                matches.append(ix)
            a,rk=measure(s[:,pi],L,Y[sl],key=='test')
            rows.setdefault(key,[]).append(a)
            if rk is not None:ranks.append(rk)
        print(j,key,np.round(t.cat(rows[key]).numpy().mean(0)[:4],3).tolist())
        del r
    z=report(j,names,rows,L,Y,check,hashes)
    z['b']=t.quantile(b,t.tensor([.05,.5,.95],device=b.device,dtype=b.dtype)).tolist()
    z['crossings']=crossings(matches,q,p,Y.cpu().numpy(),ids,weights)
    z['kd']=original(rows['test'],ranks,L,Y)
    print('official',j,z['kd'])
    save('template_retention',j,z)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
