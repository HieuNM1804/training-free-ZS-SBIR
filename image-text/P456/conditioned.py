from audit import *
P=A.parent

def match(r,g,key,side,ix,y,group):
    h=group[ix]
    a,b=[np.flatnonzero(h&(side==s)) for s in (1,0)]
    b=b[np.argsort(key[b])]
    L,R=[np.searchsorted(key[b],key[a],side=m) for m in ('left','right')]
    counts=R-L
    i=np.repeat(a,counts)
    j=b[np.repeat(L-counts.cumsum()+counts,counts)+np.arange(counts.sum())]
    assert np.array_equal(key[i],key[j])
    cross=y[ix[i]]!=y[ix[j]]
    ok=cross&(20*np.maximum(r[i],r[j])<=21*np.minimum(r[i],r[j]))
    for role,m in [('all',cross),('rank',ok),('rank_gap',ok&(abs(g[i]-g[j])<=.1))]:
        yield role,key[i[m]]//32,y[ix[i[m]]],y[ix[j[m]]]

def summary(words,i,j,ap):
    C=ap.shape[1];sizes=[len(i),len(np.unique(words)),len(set(i)),len(set(j))]
    if len(i)==0:return [*sizes,*([None]*4),0]
    d=ap[words,i]-ap[words,j]
    def agg(x):return np.bincount(i*C+j,weights=x,minlength=C*C).reshape(C,C)
    W=np.random.default_rng(42).multinomial(C,np.ones(C)/C,size=10000).astype(float)
    f=(W@agg(d)*W).sum(1);n=(W@agg(np.ones(len(d)))*W).sum(1);nz=n>0
    u,jj,c=np.unique(words,return_inverse=True,return_counts=True)
    return [*sizes,d.mean(),*np.percentile(f[nz]/n[nz],[2.5,97.5]),(np.bincount(jj,weights=d)/c).mean(),int(nz.sum())]

def collect(T,R,G,w):
    Q=[]
    for i,t in enumerate(T):
        ids,j,c=np.unique(t[1:].T.ravel(),return_counts=True,return_index=True)
        keep=(ids!=w[i])&~np.isin(ids,t[0]);pos=j[keep]
        r=R[i,1:].T.ravel()[pos].astype('i8');g=G[i,1:].T.ravel()[pos]
        assert (r>32).all() and (r<=32875).all() and np.isfinite(g).all()
        Q.append(np.column_stack([ids[keep]*32+pos//22,c[keep]>1,np.full(len(pos),i),r,g]))
    key,side,ix,r,g=np.vstack(Q).T
    return r.astype('i8'),g,key.astype('i8'),side,ix.astype('i8')

def run():
    rows=[['ext','group','mask','pairs','terms','left','right','delta','lo','hi','by_word','valid_boot']]
    previous=list(csv.DictReader((A/'word.csv').open()))
    for k in (0,1):
        d=P/f'P350/residual350a/{k}';m,y,_=read(d);idx=m['indices']
        T=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]).astype('<i4')
        z=np.load(A/f'rank{k}.npz');v=np.load(P/f'P351/{k}.npz');b=np.load(P/f'P376/{k}.npz');j=np.load(P/f'P302/{k}.npz')
        assert str(z['ids'])==hashlib.sha256(T.tobytes()).hexdigest()
        assert str(z['qsha'])==m['qsha'] and str(z['model'])==m['model']
        assert np.array_equal(y,v['y']) and np.array_equal(y,b['y'][idx]) and np.array_equal(y,j['y'][idx])
        R,G=z['r'],z['gap'];assert R.shape==G.shape==T.shape
        for c,w in enumerate(v['w']):
            if w<0:continue
            i,h,t=np.where(T==w);assert np.array_equal(R[i,h,t],v['r'][i,c])
        ap=j['ap'].astype(float).mean(0)*100;rank=b['ranks'][idx];q=collect(T,R,G,b['w'][idx])
        for name,mask in [('miss32',(rank>32).all(1)),('deep',(rank>512).all(1)),('all',np.ones(len(y),bool))]:
            for test,word,i,jj in match(*q,y,mask):
                row=[k+1,name,test,*summary(word,i,jj,ap)]
                if test=='all':
                    ref=next(t for t in previous if int(t['ext'])==k+1 and t['group']==name)
                    assert int(ref['pairs'])==row[3] and abs(float(ref['delta'])-row[7])<1e-8
                print(row);rows.append(row)
    table(A/'conditioned.csv',rows)

if __name__=='__main__':run()
