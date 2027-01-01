"""Post-hoc identifiability audit. Evaluate on saved frozen decisions only."""
from ce_rivaleval import *
def analyze_panel(j,name,L,Y):
    z=np.load(f'ce_paired_{name}{j}.npz')
    ids=z['ids'];tail=z['tail'].astype(np.int32)
    order=np.load(f'ce_ordered_{name}{j}.npy',mmap_mode='r')
    active=(tail>0)&(z['log_ratio']>0)
    real=active&(z['scores'][:,:,0]>0)
    G=L[ids].cpu().numpy(); y=Y.cpu().numpy()
    i=np.arange(len(Y))[:,None]
    a=G[order[:,:tail.shape[1]]]==y[:,None]
    b=G[order[i,tail]]==y[:,None]
    g=active&~a&b
    h=active&a&~b
    hits=g.sum(1);loss=h.sum(1)
    c=real.sum(1);opp=active.sum(1)
    can_choose=(c>0)&(c<opp)
    both=(hits>0)&(loss>0)
    # Expected number repaired minus damaged under uniform selection at matched counts.
    expect=(hits-loss)*c/np.maximum(opp,1)
    actual=(g&real).sum(1)-(h&real).sum(1)
    ceiling=np.minimum(hits,c)-np.maximum(0,c+loss-opp)
    assert np.all(ceiling>=actual)
    # Does a different choice among reversed pairs have room to improve precision?
    pct=100/tail.shape[1]
    return np.stack([opp,c,can_choose,hits>0,loss>0,both,can_choose&both,actual*pct,expect*pct,ceiling*pct,
                     (g&real).sum(1),(h&real).sum(1)],1).astype(float)

def summarize_local(a,y):
    return dict(n=len(a),counts=a[:,0:7].sum(0).tolist(),
                actual_expected_oracle=a[:,7:10].mean(0).tolist(),
                over_random=ci(a[:,7]-a[:,8],y),room_at_fixed_count=ci(a[:,9]-a[:,7],y))

def run(j):
    L,Y=target(j);y=Y.cpu().numpy()
    scores=np.load(f'ce_aprival{j}.npz')
    out={}
    for name in ['full','ab','ba']:
        x=analyze_panel(j,name,L,Y)
        a=scores[name]
        assert np.array_equal(a[:,1,3:5],x[:,10:12])
        assert np.allclose(a[:,1,2]-a[:,0,2],x[:,7],atol=1e-5)
        out[name]=summarize_local(x,y)
        if name=='full':
            delta=a[:,1,0]-a[:,0,0]
            out['avg_positive_negative_ap']=[float(delta.clip(min=0).mean()),float((-delta).clip(min=0).mean())]
            out['query_gain_by_net_hits']=[[int(m.sum()),float(delta[m].sum()/len(y))] for m in [x[:,7]>0,x[:,7]==0,x[:,7]<0]]
    out['count_names']=['eligible_pairs','swaps','partial_choice_q','possible_gain_q','possible_loss_q','both_q','partial_and_both_q']
    save('ce_locality',j,out)
if __name__=='__main__':
    init()
    for j in '12':
        for _ in range(180):
            log=Path('ce_rivaleval.log').read_text()
            if 'Traceback' in log:raise RuntimeError(log[-350:])
            if f'ce_rivaleval_{j}.json' in log:break
            time.sleep(5)
        else:raise TimeoutError('Waiting for frozen evaluator')
        assert digest(f'ce_rivaleval_{j}.json') in log
        run(j)
    print('DONE')
