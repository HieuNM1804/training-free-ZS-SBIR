"""Changing concentration on fixed pairs, then testing full-gallery competition."""
from direct_core import features,labels,post,evaluate,independent,summarize,interval,init,save,t,np
from scipy.stats import hypergeom
from torch.nn.functional import normalize


def pairs(q,b,T,pos,neg):
    # Use the same two endpoints across all interventions. Labels already used to define pairs.
    out={}
    for i in range(0,len(q),192):
        sl=slice(i,i+192)
        x=q[sl].double()
        v=b[pos[sl]].double()
        w=b[neg[sl]].double()
        a,h,k=[m@T.T for m in (x,v,w)]
        def record(name,val):
            out.setdefault(name,[]).append(val.cpu())
        record('cosine',(x*(v-w)).sum(1))
        record('cov',((a-a.mean(1,keepdim=True))*(h-k)).mean(1))
        for f,g in [(1,1),(2,2),(3,3),(4,4),(2,4),(4,2)]:
            s=(22.5*f*a).softmax(1)
            l=(22.5*g*h).softmax(1)
            r=(22.5*g*k).softmax(1)
            record(str(f)+str(g),((s*l).sum(1)/(s*r).sum(1)).log())
            if f==4 and g==4:
                record('unit',((s*normalize(l)).sum(1)/(s*normalize(r)).sum(1)).log())
                u=s*l
                z=s*r
                record('winner_pos',u.max(1).values/u.sum(1))
                record('winner_neg',z.max(1).values/z.sum(1))
                record('qmax',s.max(1).values)
    return {k:t.cat(v).numpy() for k,v in out.items()}


def group(mask,vals,rows,y):
    a={k:x[mask] for k,x in vals.items()}
    out=dict(n=int(mask.sum()),classes=len(np.unique(y[mask])),
      pair_rate={k:float(100*(v>0).mean()) for k,v in a.items() if k not in ('winner_pos','winner_neg','qmax')},
      median={k:float(np.median(v)) for k,v in a.items()},
      hits={k:int((x[mask,4]>0).sum()) for k,x in rows.items()},
      correct={k:float(x[mask,4].mean()) for k,x in rows.items()})
    return out


@t.inference_mode()
def run(j):
    F,H,Q,B,U,V,hashes=features(j)
    _,L,Y,pi=labels(j)
    T=U.double()
    b=post(B.double(),T)
    r=post(B.double()/2,T)
    n=normalize(b)
    Z=T-T.mean(0)
    P=(Z.T@Z)/len(T)
    rows={}
    pos=[]
    neg=[]
    for start in range(0,len(Q),512):
        sl=slice(start,start+512)
        q=Q[sl].double()
        p=post(q,T)
        h=post(q/2,T)
        y=Y[sl]
        score={'fp':F[sl]@H.T,'cosine':Q[sl]@B.T,'cov':(q@P)@B.double().T,
               '44':p@b.T,'24':h@b.T,'42':p@r.T,'22':h@r.T,'unit':normalize(p)@n.T}
        for name,d in score.items():
            rows.setdefault(name,[]).append(evaluate(d[:,pi],L,y,j).cpu())
        s=score['44'][:,pi]
        same=L[None]==y[:,None]
        pos.append(pi[s.masked_fill(~same,-1).argmax(1)])
        neg.append(pi[s.masked_fill(same,-1).argsort(dim=1,descending=True,stable=True)[:,199]])
    a={k:t.cat(v).double().numpy() for k,v in rows.items()}
    y=Y.cpu().numpy()
    d=summarize(a,y,'44')
    cut=hypergeom.ppf(.95,len(H),np.bincount(L.cpu().numpy()),200)[y]
    x=a['fp'][:,4]
    z=a['44'][:,4]
    val=pairs(Q,B,T,t.cat(pos),t.cat(neg))
    d['groups']={k:group(mask,val,a,y) for k,mask in [
        ('strong_fp',(x>cut)&(z==0)),('strong_p376',(z>cut)&(x==0)),
        ('both_miss',(x==0)&(z==0)),('weak_fp',(x<=cut)&(x>0)&(z==0))]}
    assert (val['44'][z==0]<0).all() and (val['44'][z>0]>=0).all()
    print(j,{k:np.round([v[0],v[2],v[3]],3).tolist() for k,v in d['metrics'].items()})
    print(j,d['groups']['strong_fp'])
    d.update(inputs=hashes,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    save('direct_score_loss',j,d)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
