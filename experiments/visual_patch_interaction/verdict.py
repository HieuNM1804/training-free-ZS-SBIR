from report import *

def decide(meta,z,b):
    m=read(D/'paired.json');broad=read(D/'breadth.json')['Padd-FP']
    tests={};vals={}
    for key in ['FP','Qproj','P01','Psham','Row','Col','Avg','Mean','Swap','Angle','Qadd']:
        v=m['Padd-'+key]['ap'];vals[key]=v
        tests[key]=bool(v['ci95'][0]>0 and (key not in ['FP','Qproj','P01','Psham'] or (v['mean']>=2 and v['loo'][0]>0)))
    vals['no_direct']=m['P01add-P01']['ap'];tests['no_direct']=bool(vals['no_direct']['ci95'][0]>0)
    c=m['Padd-FP']['transitions']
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
    drift=[d for s in diagnostics['shards'] for d in s['drift'] if d['mode']=='Padd']
    write('decision.json',dict(gates=tests,pass_science=all(tests.values()),exact_order=not drift,drift=drift,contrasts=vals))
    print('decision',tests)
