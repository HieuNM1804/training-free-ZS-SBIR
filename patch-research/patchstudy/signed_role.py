from send import run,R
import csv,json
src='''from pathlib import Path
import numpy as np,hashlib,json
r=Path('/content/fp80_b32/patchstudy');out=[]
for j in '12':
 path=r/f'anti_{j}.npz';assert hashlib.sha256(path.read_bytes()).hexdigest() in (r/'anti.log').read_text()
 d=np.load(path);names=d['names'].tolist();assert names[9:58]==['neg'+str(i) for i in range(49)] and names[58:]==['pos'+str(i) for i in range(49)]
 a=d['ap'].astype(float);f=a[:,0,None];b=a[:,2];n=a[:,9:58];p=a[:,58:];ii=np.arange(49);rim=(abs(ii//7-3)==3)|(abs(ii%7-3)==3)
 for name,mask in [('all',ii>=0),('inner',~rim),('rim',rim)]:
  u=p[:,mask]-f;v=n[:,mask]-f;bad=u<=-10;use=v>=10;sel=bad.sum(1)>0;rate=use.mean(1);pr=(bad&use).sum(1)/bad.sum(1).clip(1)
  # Random reassignment of negative directions within this sketch and this set of locations, exact expectation.
  baseline=(bad.sum(1)*rate).sum()/bad.sum();true=(bad&use).sum()/bad.sum()
  best_p=np.maximum(0,u.max(1))+f[:,0];best_n=np.maximum(0,v.max(1))+f[:,0];both=np.maximum(best_p,best_n)
  out.append([j,name,len(f),bad.sum().item(),true,baseline,true-baseline,rate.mean(),best_p.mean(),best_n.mean(),both.mean(),(both-best_p).mean(),(both-best_n).mean(),np.mean((best_p<=f[:,0])&(best_n>=f[:,0]+10)),np.mean((best_n<=f[:,0])&(best_p>=f[:,0]+10))])
print('SIGNDATA'+json.dumps(out))'''
if __name__=='__main__':
 text=run(src,'Signed patch diagnostics on existing APs')
 assert 'SIGNDATA' in text,text[:300];rows=json.loads(text.split('SIGNDATA')[-1]);assert len(rows)==6
 with (R/'signed_role.csv').open('w',newline='') as h:
  w=csv.writer(h);w.writerow('split region n bad_rows actual expected gap base_rate oracle_positive oracle_subtract oracle_both over_positive over_subtract only_subtract10 only_positive10'.split());w.writerows(rows)
 for row in rows:print(*row[:2],*[round(x,5) for x in row[4:]])
