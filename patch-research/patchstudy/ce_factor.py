from ce_eval import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    H=center(G)
    rows={}
    mask=[]
    # Cross sketch readout (original vs no CLS key) and photo readout
    # (original vs fixed query, no CLS key), holding everything else fixed.
    for gname,images in [('g',G),('b',B)]:
        P=post(images,T)
        for i in range(0,len(F),128):
            b=slice(i,i+128)
            if gname=='g':
                seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
                mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
            for qname,x in [('a',A),('q',Q)]:
                s=post(x[b],T)@P.T
                ix=s.topk(200,1).indices
                for name,r in [('direct',s),('native',H[ix].mean(1)@H.T),('fp',m.H[ix].mean(1)@m.H.T)]:
                    rows.setdefault(qname+gname+'_'+name,[]).append(metric(r,L,Y[b],j).cpu())
        del P
    d=evaluate(j,rows,'factor')
    z=np.load(f'ce_apbase{j}.npz')
    assert np.array_equal(z['y'],Y.cpu().numpy())
    for name,k in zip(['direct','native','fp'],['p376','lex2native','lex2fp']):
        assert np.allclose(d['qb_'+name],z[k],atol=1e-4)
    out=results(d,t.cat(mask).numpy())
    out['vs_ag_native']={k:ci(v[:,0]-d['ag_native'][:,0],z['y']) for k,v in d.items() if not k.endswith('direct')}
    out['sha']=digest(f'ce_apfactor{j}.npz')
    save('ce_factor',j,out)
init()
for j in '12':run(j)
print('DONE')
