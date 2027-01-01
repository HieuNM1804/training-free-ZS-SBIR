"""Audit which vocabulary entries are lost for relevant vs irrelevant photos. No effect on ranking."""
from ce_read import *
from gallery import paths

@t.inference_mode()
def run(j):
    V,m,F,A,G,T,Q,B=load(j)
    L,Y=target(j)
    names=paths('sketchy_'+j)[0]
    ix=context(G)
    W=t.zeros((len(G),len(G)),device=G.device).scatter_(1,ix,1./ix.shape[1])
    M=W@post(B,T)
    del W
    Z=M.square().sum(1,keepdim=True)
    state=np.load(f'ce_apagreement{j}.npz')
    diff=state['power'][:,0]-state['mean'][:,0]
    rows=[]
    for k,n in enumerate(names):
        h=L==k
        q=post(Q[Y==k],T).mean(0)
        pos=M[h];neg=(M.sum(0)-pos.sum(0))/(len(M)-len(pos))
        true=pos.mean(0)>neg
        # Exact loss in class mean similarity from entries below sum of squares.
        # Use target label only to interpret class-average attenuation, never as an input.
        d=(pos-pos.square()/Z[h]).clamp_min(0).mean(0)*q
        support=pos.mean(0)*q
        w=H=pos.square()/Z[h]
        gain=(w-pos).clamp_min(0).mean(0)*q
        rows.append([n,*[round(float(a),5) for a in (diff[(Y==k).cpu().numpy()].mean(),d.sum()/support.sum(),d[true].sum()/d.sum(),gain.sum()/support.sum(),(q@H.mean(0))/(q@pos.mean(0))) ]])
    save('ce_lost',j,{'columns':['class','delta_ap','attenuated_fraction','fraction_lost_enriched','gained_fraction','same_class_score_ratio'],'rows':rows})
init()
for j in '12':run(j)
print('DONE')
