from ce_eval import *

def vocabulary(P,H,k=200):
    groups=[]
    for prob in P.T.split(256):
        ii=prob.topk(k,dim=1).indices
        groups.append(H[ii].mean(1))
    return t.cat(groups)

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j);L,Y=target(j);P=post(B,T);H=center(G)
    W=vocabulary(P,H); W2=vocabulary(P,m.H);w=W.norm(dim=1);mw=W.mean(0);rng=t.Generator(device='cuda').manual_seed(42);perm=t.randperm(len(T),generator=rng,device='cuda');o={};mask=[]
    print(j,'word support',w.mean().item(),w.std().item(),flush=True)
    for i in range(0,len(F),128):
        b=slice(i,i+128);s=post(Q[b],T);y=Y[b];seed=((F[b]-m.mu)@m.G.T).topk(200,1).indices
        mask.append((L[seed]==y[:,None]).sum(1).cpu()<100)
        # Compare per-word reconstruction, word prevalence, and destroyed support reliability.
        for name,score in [('raw',(s@W)@H.T),('fp',(s@W2)@m.H.T),('equal',(s@normalize(W,dim=1))@H.T),('reliability',((s*w.square())@W)@H.T),('sham',((s*w[perm].square())@W)@H.T),('one',W[s.argmax(1)]@H.T),('native',(post(A[b],T)@W)@H.T)]:
            o.setdefault(name,[]).append(metric(score,L,y,j).cpu())
    hard=t.cat(mask).numpy();d=evaluate(j,o,'word');out=results(d,hard);y=Y.cpu().numpy();z=np.load(f'ce_apbase{j}.npz')
    for k in ['raw','reliability','fp']:out['vs_'+k]=ci(d[k][:,0]-z['lex2fp'][:,0],y)
    out['sha']=digest(f'ce_apword{j}.npz');save('ce_word',j,out)
if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
