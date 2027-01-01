"""How informative is cross-photo return for deployment without neighbors?"""
from two_word import post,init,save,paths,measure,np,t,load_words,assess
from lexical_transfer import squared,context,interval


def build(x,T):
    p=post(x,T)
    W=t.zeros(len(x),len(x),device=x.device).scatter_(1,context(x,200),1/200)
    m=W@p
    del W
    M=squared(m)
    perm=t.tensor(np.random.default_rng(42).permutation(len(x)),device=x.device)
    z=p.sum(0)
    r=(p*m).sum(0)/z
    rank=dict(test=r-m.mean(0),plain=r,original=z,freq=M.mean(0),
              self=p.square().sum(0)/z-p.mean(0),sham=(p*m[perm]).sum(0)/z-m.mean(0))
    assert all(t.isfinite(v).all() for v in rank.values())
    return M,{k:a.argsort(descending=True,stable=True)[:256] for k,a in rank.items()}


def evaluate(j,V,m,G,Q,B,T,L,Y,idx,source,target):
    M,order=target[0],source[1]
    perm=t.tensor(np.random.default_rng(42).permutation(len(idx)),device=G.device)
    labels=L[idx[perm]]
    codes={k+str(n):v[:n] for n in (32,64,128,256) for k,v in order.items()}
    D={k:post(G[idx],T[v]) for k,v in codes.items()}
    fixed=post(B[idx],T)
    pi=M.mean(0)
    rows={}
    choices=[]
    for i in range(0,len(Q),512):
        sl=slice(i,i+512)
        q=post(Q[sl],T)
        choices.append((q*pi).argmax(1))
        y=Y[sl].cuda()
        for k,terms in codes.items():
            s=q[:,terms]@D[k].T
            rows.setdefault(k,[]).append(measure(s[:,perm],labels,y,j).cpu())
        for k,s in [('fp',V[sl,0].cuda()@m.G[idx].T),('qg',q@M.T),('p376',q@fixed.T)]:
            rows.setdefault(k,[]).append(measure(s[:,perm],labels,y,j).cpu())
    mx=t.cat(choices)
    first=source[0].argmax(1).unique()
    stats={k:[int((~t.isin(v,first)).sum()),float(t.isin(mx,v).float().mean())] for k,v in codes.items()}
    return {k:t.cat(v).double() for k,v in rows.items()},stats


def summarize(Y,names,rows):
    z=assess({k:[x] for k,x in rows.items()},Y,'test64')
    y=Y.numpy()
    d={k:(rows['test64'][:,0]-rows[k][:,0]).numpy() for k in ('fp','qg','p376','freq64','self64','plain64')}
    z['per_class']={names[c]:[int((y==c).sum()),float(rows['test64'][y==c,0].mean()),
                   *[float(a[y==c].mean()) for a in d.values()]] for c in np.unique(y)}
    z['loo']={k:[min(l),max(l)] for k,a in d.items() for l in [[float(a[y!=c].mean()) for c in np.unique(y)]]}
    z['by_size']={str(n):interval((rows['test'+str(n)][:,0]-rows['freq'+str(n)][:,0]).numpy(),y)
                  for n in (32,64,128,256)}
    print({k:round(v[0],3) for k,v in z['metrics'].items()})
    return z


@t.inference_mode()
def run(j):
    V,m,_,G,Q,B,T=load_words(j)
    names,_,gl,_,Y=paths('sketchy_'+j)
    args=(j,V,m,G,Q,B,T,gl.cuda(),Y)
    full=build(G,T)
    a,stats=evaluate(*args,t.arange(len(G),device=G.device),full,full)
    out=dict(whole=summarize(Y,names,a),coverage=[stats],terms64={k:v[:64].tolist() for k,v in full[1].items()})
    del full
    h=t.tensor(np.random.default_rng(42).permutation(len(G)),device=G.device).chunk(2)
    both=[build(G[v],T) for v in h]
    results=[]
    for i in range(2):
        b,stats=evaluate(*args,h[i],both[1-i],both[i])
        out['coverage'].append(stats)
        results.append(b)
    rows={k:(v+results[1][k])/2 for k,v in results[0].items()}
    out.update(transfer=summarize(Y,names,rows),device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    save('word_return',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
