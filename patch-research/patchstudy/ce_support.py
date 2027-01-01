from ce_eval import *

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    P=post(B,T)
    rows={}
    mask=[]
    idx=[]
    for i in range(0,len(G),512):
        r=G[i:i+512]@G.T
        r[:,i:i+len(r)].fill_diagonal_(-2.)
        idx.append(r.topk(200,1).indices)
    idx=t.cat(idx)
    assert (idx!=t.arange(len(G),device=G.device)[:,None]).all()
    for i in range(0,len(F),96):
        b=slice(i,i+96)
        s=post(Q[b],T)@P.T
        seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
        mask.append((L[seed]==Y[b,None]).sum(1).cpu()<100)
        for u in range(0,len(s),24):
            y=Y[i+u:i+min(len(s),u+24)]
            z=s[u:u+24]
            r=z.argsort(1,descending=True).argsort(1).float()+1
            vals=z[:,idx]
            top=vals.amax(2)
            scores={'max':top,'mean':vals.mean(2),'remove_max':(vals.sum(2)-top)/199,
               'logmean':vals.clamp_min(1e-35).log().mean(2)}
            del vals
            ranks=r[:,idx]
            scores['mean_rank']=-ranks.mean(2)
            scores['mean_log_rank']=-ranks.log().mean(2)
            scores['hit200']=(ranks<=200).float().mean(2)
            del ranks
            for k,w in scores.items():
                rows.setdefault(k,[]).append(metric(w,L,y,j).cpu())
    d=evaluate(j,rows,'support')
    z=np.load(f'ce_apbase{j}.npz')
    assert np.array_equal(z['y'],Y.cpu().numpy())
    out=results(d,t.cat(mask).numpy())
    out['vs_native']={k:ci(v[:,0]-z['lex2native'][:,0],z['y']) for k,v in d.items()}
    out['sha']=digest(f'ce_apsupport{j}.npz')
    save('ce_support',j,out)
init()
for j in '12':run(j)
print('DONE')
