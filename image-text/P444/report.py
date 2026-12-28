from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','group','outcome','contrast','n','base','value','delta','lo','hi','wins','C','plus','minus']];checks=[]
for k in range(2):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P376/{k}.npz');r=np.load(A.parent/f'P442/{k}.npz');h=np.load(A.parent/f'P301/{k}.npz');y=z['y'];ap=z['ap'].astype(float)*100;bad=z['above']>0;core=np.diff(r['ptr'])>0
 assert all(str(r[t])==str(z[t]) for t in ('qsha','psha','gallery','gridsha')) and np.array_equal(y,b['y']) and np.array_equal(y,h['y'])
 drift=abs(ap[:,0]-100*b['scores'][:,k,0].astype(float));print('verify',k+1,drift.max(),sum(core&~bad[:,0]),(z['ids']!=h['h'][:,:2]).sum(),ap.mean(0))
 assert drift.max()<.0001 and np.array_equal(ap[:,0],ap[:,3]) and not (core&~bad[:,0]).any()
 checks.append(dict(n=len(y),max_AP_error=drift.max(),id_diff=int((z['ids']!=h['h'][:,:2]).sum()),active=int(core.sum()),bad=int(bad[:,0].sum())))
 for group,m in [('all',y>=0),('P442',core),('rest',~core),('bad',bad[:,0]),('clean',~bad[:,0])]:
  for tag,v in [('AP',ap),('no_error',100.*(~bad)),('contribution',ap*m[:,None])]:
   for i,j in [(1,0),(2,0),(1,2)]:
    use=m if tag!='contribution' else y>=0;d=v[use,i]-v[use,j];row=[k+1,group,tag,f'{i}-{j}',int(m.sum()),v[use,j].mean(),v[use,i].mean(),*ci(d,y[use])];rows.append(row)
    if (group=='P442' or (group in ['all','clean','bad'] and tag!='contribution')):print(*row[:5],np.round(row[5:10],5))
table(A/'results.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))
