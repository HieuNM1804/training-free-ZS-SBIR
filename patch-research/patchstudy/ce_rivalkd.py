"""Independent KD replay from saved order and local flags, also audit the eligibility bottleneck."""
from ce_rivaleval import checked, NAMES
from ce_rivals import target, grade_order
from selcore import *
from tf_sbir import metrics

def run(j):
    L,Y=target(j)
    result=np.load(f'ce_aprival{j}.npz')
    assert np.array_equal(result['y'],Y.cpu().numpy())
    z=np.load(f'ce_paired_full{j}.npz')
    z_tail=z['tail']
    Lcpu,Ycpu=L.cpu().numpy(),Y.cpu().numpy()
    src=Path(f'ce_ordered_full{j}.npy')
    info=json.loads(Path(f'ce_decision_{j}.json').read_text())['full']
    checked(src,info['rank'])
    checked(f'ce_paired_full{j}.npz',info['flags'])
    assert np.array_equal(z['ids'],np.arange(len(L)))
    order=np.load(src,mmap_mode='c')
    moved=(z['tail']>0)&(z['log_ratio']>0)
    accepted=moved&(z['scores'][:,:,0]>0)
    assert int(moved.sum())==info['reversed']
    demoted=accepted.sum(1)
    assert np.array_equal(demoted,result['full'][:,1,5])
    allrows=[];potential=[];decomp=[]
    for i in range(0,len(order),96):
        sl=slice(i,i+96)
        base=order[sl].astype(np.int64)
        assert np.array_equal(np.sort(base,axis=1),np.broadcast_to(np.arange(len(L)),base.shape))
        early=np.arange(200)[None,:]
        row=np.arange(len(base))[:,None]
        later=z_tail[sl].astype(np.int64)
        a,b=base[row,early],base[row,later]
        correct=lambda ids:Lcpu[ids]==Ycpu[sl,None]
        good=(~correct(a))&correct(b)&moved[sl]
        bad=correct(a)&(~correct(b))&moved[sl]
        decomp.append(np.stack([good.sum(1),bad.sum(1)],1))
        def replace(use):
            c=base.copy()
            u,v=np.where(use)
            c[u,v]=b[u,v]
            c[u,later[u,v]]=a[u,v]
            return c
        # The upper endpoint for P@200 uses labels. Not an AP@200 bound.
        best=replace(good)
        potential.append(grade_order(t.tensor(best,device='cuda'),L,Y[sl],j,200).cpu().numpy())
        actual=replace(accepted[sl])
        order_scores=t.empty(actual.shape,dtype=t.float32)
        order_scores.scatter_(1,t.from_numpy(actual),t.linspace(.9,-.9,len(L)).expand_as(order_scores))
        allrows.append(metrics.evaluate_batch(list(zip(order_scores,Y[sl].cpu())),L.cpu(),0 if j=='1' else 200,100 if j=='1' else 200).numpy()*100)
    vals=np.concatenate(allrows).astype(float)
    opp=np.concatenate(potential);cor=np.concatenate(decomp)
    diff=np.abs(vals-result['full'][:,1,:2])
    assert diff.max()<1e-3
    cov=np.load(f'ce_rivals_local_full{j}.npz')['x']
    out={'kd':vals.mean(0).tolist(),'max_diff':diff.max(0).tolist(),
         'eligible_good_bad':cor.sum(0).tolist(),'possible_at_least_one':(cor>0).sum(0).tolist(),
         'oracle_after_flip':opp.mean(0).tolist(),'n':len(vals),
         'true_switches':int(demoted.sum()),'affected_queries':int((demoted>0).sum()),
         'eligible_fraction':(cor.sum(0)/cov[:,3:5].sum(0)).tolist()}
    save('ce_rivalkd',j,out)

if __name__=='__main__':
    init()
    for j in '12':
        for _ in range(180):
            log=Path('ce_rivaleval.log').read_text()
            if 'Traceback' in log:raise RuntimeError(log[-350:])
            if f'ce_rivaleval_{j}.json' in log:break
            time.sleep(5)
        else:raise TimeoutError('Waiting for evaluated rankings')
        assert digest(f'ce_rivaleval_{j}.json') in log
        run(j)
    print('DONE')
