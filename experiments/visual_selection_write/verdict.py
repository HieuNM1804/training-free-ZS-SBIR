"""Lock all gates to the Fcut contrast, never choose the best arm."""
from report import *

def decide(meta,z,b):
    m=read(D/'paired.json'); ledger=read(D/'loss_account.json');
    broad=read(D/'breadth.json')['Fcut-FP'];ap=z['ap_all'].astype(float)*100
    interaction=b.ci(b.total(ap[:,7]-ap[:,5]-ap[:,6]+ap[:,1]))
    tests={};vals={}
    for key in ['FP','Qproj','P01','Psham','Shuffle','Mean','Angle','Norm','Linear']:
        v=m['Fcut-'+key]['ap'];vals[key]=v
        tests[key]=bool(v['ci95'][0]>0 and (key not in ['FP','Qproj','P01','Psham'] or (v['mean']>=2 and v['loo'][0]>0)))
    tests['natural']=bool(interaction['ci95'][0]>0)
    c=m['Fcut-FP']['transitions']
    tests['fixed']=c['fixed']>c['broken'];tests['entered']=c['entered200']>c['left200']
    tests['breadth']=broad['other_positives']['ci95'][0]>0
    for h,k in enumerate([1,0,2]):
        t=z['path_data'][:,h]
        for j,scale in [(1,'raw'),(5,'standard')]:
            name=MODES[k]+'_'+scale
            tau=t[:,6]-t[:,1]
            vals[name]=b.ci(b.total(tau[:,j]-tau[:,j+1]),b.total(t[:,k,0]))
            if k in [0,1]:tests['margin_'+name]=bool(vals[name]['ci95'][0]>0)
    diagnostics=read(D/'validation.json')
    drift=[d for s in diagnostics['shards'] for d in s['drift'] if d['mode']=='Fcut']
    write('decision.json',dict(gates=tests,pass_science=all(tests.values()),exact_order=not drift,drift=drift,interaction=interaction,contrasts=vals))
    print('decision',tests)
