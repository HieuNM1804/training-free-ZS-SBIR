"""Separate target-only leading coordinates from words that never lead."""
from lexical_transfer import make,interval
from two_word import post,init,save,paths,measure,np,t,load_words,assess


def one(j,G,Q,T,L,Y,ids,source,target):
    v=source.topk(2,1).indices
    a=v[:,0].unique()
    two=v.flatten().unique()
    w=target.argmax(1)
    heads=w.unique()
    b=heads[~t.isin(heads,a)]
    ab=t.cat([a,b])
    cc=two[~t.isin(two,ab)]
    freq=source.mean(0).argsort(descending=True,stable=True)[:len(two)]
    groups=dict(a=a,ab=ab,b=b,abc2=t.cat([ab,cc]),two=two,freq=freq)
    bank={k:target[:,v] for k,v in groups.items()}
    for k in ('a','two','freq'):
        m='solo_'+k
        groups[m]=groups[k]
        bank[m]=post(G[ids],T[groups[k]])
    perm=t.tensor(np.random.default_rng(42).permutation(len(ids)),device=G.device)
    lab=L[ids][perm]
    rows={}
    diagnostics=[]
    pi=target.mean(0)
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        q=post(Q[sl],T)
        s={k:q[:,v]@bank[k].T for k,v in groups.items()}
        s['full']=q@target.T
        # Recompute the complement directly to avoid cancellation at small scores.
        z=q.clone()
        z[:,b]=0
        s['ac']=z@target.T
        del s['b']
        mx=(q*pi).argmax(1)
        y=Y[sl].cuda()
        for k,d in s.items():
            rows.setdefault(k,[]).append(measure(d[:,perm],lab,y,j).cpu())
        rel=y[:,None]==L[ids][None]
        mass=(s['a']*rel).sum(1)/(s['full']*rel).sum(1)
        diagnostics.append(t.stack([t.isin(mx,a).float(),t.isin(mx,b).float(),mass],1).cpu())
    miss=(~t.isin(w,a)).float()
    rates={str(int(c)):float(miss[L[ids]==c].mean()) for c in Y.unique()}
    return {k:t.cat(v).double() for k,v in rows.items()},t.cat(diagnostics).numpy(),rates,[len(a),len(b),len(cc),len(two)]


def part(rows):
    a,ab,ac,full=[rows[k][:,0].numpy() for k in ('a','ab','ac','full')]
    b=(ab-a+full-ac)/2
    return np.c_[full-a,b,full-a-b]


@t.inference_mode()
def run(j):
    V,m,A,G,Q,B,T=load_words(j)
    names,_,L,_,Y=paths('sketchy_'+j)
    halves=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    M=[make(G[h],T)[1] for h in halves]
    halves_data=[one(j,G,Q,T,L.cuda(),Y,halves[i],M[1-i],M[i]) for i in range(2)]
    rows={k:(v+halves_data[1][0][k])/2 for k,v in halves_data[0][0].items()}
    diag=np.concatenate([a[1] for a in halves_data])
    per=np.concatenate([part(a[0]) for a in halves_data])
    out=assess({k:[v] for k,v in rows.items()},Y,'full')
    d=part(rows)
    out['attribution']=[interval(r,Y) for r in d.T]
    out['contrasts']={k+'-'+v:interval((rows[k][:,0]-rows[v][:,0]).numpy(),Y) for k,v in
          [('two','a'),('two','freq'),('abc2','ab'),('solo_two','solo_a'),('solo_two','solo_freq')]}
    out['strata']={}
    for name,mask in [('a',diag[:,0]>.5),('b',diag[:,1]>.5),('c',diag[:,:2].sum(1)<.5)]:
        if mask.any():out['strata'][name]=[int(mask.sum()),*per[mask].mean(0).tolist(),float(diag[mask,2].mean())]
    out['classes']={}
    y=Y.numpy()
    for c in np.unique(y):
        pick=y==c
        out['classes'][names[c]]=[int(pick.sum()),float(np.mean([a[2][str(c)] for a in halves_data])),
          float(diag[np.tile(pick,2),2].mean()),*d[pick].mean(0).tolist(),float(d[~pick,0].mean())]
    out.update(counts=[a[3] for a in halves_data],device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    print(j,out['counts'],out['attribution'],out['strata'])
    print({k:round(v[0],3) for k,v in out['metrics'].items()})
    save('omitted',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
