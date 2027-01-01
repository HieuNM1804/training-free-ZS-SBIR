"""Resolve the largest transfer discrepancy by matching the score matrix exactly."""
from ce_transfer import grade_tokens
from ce_read import *

def ref(scores,labels,y,j):
    ranks=np.argsort(-scores,kind='stable',axis=1)
    if j=='2':ranks=ranks[:,:100]
    hits=labels[ranks]==int(y)
    den=np.maximum(hits.sum(1),1)
    return 100*(hits*np.cumsum(hits,1)/np.arange(1,hits.shape[1]+1)).sum(1)/den

@t.inference_mode()
def run(j):
    V,m=loadce(j)
    L,Y=target(j)
    a,b=np.array_split(np.random.default_rng(42).permutation(len(L)),2)
    original=json.loads(Path(f'ce_source_{j}.json').read_text())
    results=[]
    for ids in [a,b]:
        idx=Index(m.G[ids])
        labels=L[ids]
        rhs=labels.cpu().numpy()
        for i in range(0,len(V),1920):
            x=V[i:i+16].cuda()
            y=Y[i:i+len(x)]
            value=grade_tokens(x,idx,labels,y,j)[0].cpu().numpy()
            batched=(x.flatten(0,1)@idx.G.T)[:50].cpu().numpy()
            single=(x[0]@idx.G.T).cpu().numpy()
            ap=ref(batched,rhs,y[0],j)
            one=ref(single,rhs,y[0],j)
            results.append(np.stack([np.abs(value-ap),np.abs(value-one),
                                     np.abs(batched-single).max(1),np.abs(ap-one)],1))
    z=np.concatenate(results)
    assert z[:,0].max()<5e-5
    assert abs(z[:,1].max()-original['ab']['max_cpu_error'])<1e-7
    assert z[:,2].max()<1e-5
    assert len(z)==original['ab']['ap_checks']
    save('ce_precision',j,dict(rankings=len(z),same_scores_max_ap=float(z[:,0].max()),
            separate_gemm_max_ap=float(z[:,1].max()),max_score_difference=float(z[:,2].max()),
            independent_ap_difference_gt_1e_5=int((z[:,3]>1e-5).sum())))

if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
