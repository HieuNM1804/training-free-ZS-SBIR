from ce_eval import *
@t.inference_mode()
def run(j):
 V,m,F,A,G,T,Q,B=load(j); L,Y=target(j); H=center(G); P=post(B,T); o={}; mask=[]
 for i in range(0,len(F),128):
    x=V[i:i+128].cuda();b=slice(i,i+len(x));y=Y[b];k,u=m.choose(x);p=x[t.arange(len(x)),k];f=F[b];tq=post(Q[b],T);s=tq@P.T
    seed=((f-m.mu)@m.G.T).topk(200,1).indices;li=s.topk(200,1).indices
    mask.append((L[seed]==y[:,None]).sum(1).cpu()<100)
    # Characterize the signal across spaces and test average query expansion fairly.
    for name,score in [('fp',f@m.G.T),('clip',A[b]@G.T),('clip_center',(A[b]-G.mean(0))@H.T),('p376',s),('old',p@m.G.T),('qe',u@m.H.T),('lex2fp',m.H[li].mean(1)@m.H.T),('lex2native',H[li].mean(1)@H.T),('fp2native',H[seed].mean(1)@H.T)]:
        o.setdefault(name,[]).append(metric(score,L,y,j).cpu())
 hard=t.cat(mask).numpy();d=evaluate(j,o,'base');assert hard.sum() in [3158,4407];q=d['p376'][:,0];a=d['qe'][:,0];s=d['old'][:,0];out=results(d,hard)
 out.update(n=int(hard.sum()),oracle_select=float(np.maximum(a,q).mean()),oracle_patch=float(np.maximum(s,q).mean()),archive=digest(f'ce_apbase{j}.npz'))
 save('ce_base',j,out)
init()
for j in '12':run(j)
print('DONE')
