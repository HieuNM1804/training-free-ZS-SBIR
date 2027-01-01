from ce_eval import *


def context(x,k=200):
    rows=[]
    for i in range(0,len(x),512):
        r=x[i:i+512]@x.T
        r[:,i:i+len(r)].fill_diagonal_(-2.)
        rows.append(r.topk(k,1).indices)
    idx=t.cat(rows)
    assert (idx!=t.arange(len(x),device=x.device)[:,None]).all()
    return idx


def pool(x,idx):
    return t.cat([v[:,idx].mean(2) for v in x.split(16)])


@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    native=context(G)
    fp=context(m.G)
    both=[('native',native),('fp',fp)]
    rows={}
    mask=[]
    for gname,images in [('g',G),('b',B)]:
        P=post(images,T)
        for i in range(0,len(F),128):
            b=slice(i,i+128)
            if gname=='g':
                seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
                mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
            for qname,x in [('a',A),('q',Q)]:
                s=post(x[b],T)@P.T
                for name,idx in both:
                    rows.setdefault(qname+gname+'_'+name,[]).append(metric(pool(s,idx),L,Y[b],j).cpu())
        del P
    d=evaluate(j,rows,'read')
    z=np.load(f'ce_apsupport{j}.npz')
    assert np.array_equal(z['y'],Y.cpu().numpy())
    assert abs(d['qb_native'][:,0].mean()-z['mean'][:,0].mean())<1e-3
    out=results(d,t.cat(mask).numpy())
    out['vs_qb_native']={k:ci(v[:,0]-d['qb_native'][:,0],z['y']) for k,v in d.items()}
    out['sha']=digest(f'ce_apread{j}.npz')
    save('ce_read',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
