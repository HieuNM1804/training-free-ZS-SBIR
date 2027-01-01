from ce_eval import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    P=post(B,T)
    P2=P.square()
    H=center(G)
    rows={}
    mask=[]
    for i in range(0,len(F),128):
        b=slice(i,i+128)
        q=post(Q[b],T)
        match=q@P.T
        same=q.square()@P2.T
        different=(match.square()-same).clamp_min(0)
        seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
        mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
        for k,s in [('same',same),('distinct',different)]:
            ix=s.topk(200,1).indices
            rows.setdefault(k,[]).append(metric(s,L,Y[b],j).cpu())
            for name,g in [('fp',m.H),('native',H)]:
                rows.setdefault(k+'_'+name,[]).append(metric(g[ix].mean(1)@g.T,L,Y[b],j).cpu())
    d=evaluate(j,rows,'pairs')
    z=np.load(f'ce_apbase{j}.npz')
    assert np.array_equal(z['y'],Y.cpu().numpy())
    out=results(d,t.cat(mask).numpy())
    out['diff']={k:ci(v[:,0]-z['p376' if '_' not in k else 'lex2'+k.split('_')[1]][:,0],z['y']) for k,v in d.items()}
    out['sha']=digest(f'ce_appairs{j}.npz')
    save('ce_pairs',j,out)
init()
for j in '12':run(j)
print('DONE')
