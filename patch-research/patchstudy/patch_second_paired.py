from send import R,run
import json,csv
refs=list(csv.DictReader((R/'profile_about.csv').open())); base=list(csv.DictReader((R/'patch_second.csv').open()))
code='''from pathlib import Path
import hashlib,numpy as np,json
out=[]
for ref in refs:
 j=ref['split'];f=Path('/content/fp80_b32/patchstudy')/('profile49_'+j+'.npz');assert hashlib.sha256(f.read_bytes()).hexdigest()==ref['sha256']
 z=np.load(f,allow_pickle=False);a=z['ap'].astype(float);fp=a[:,0];p=a[:,1:];n=len(fp);assert p.shape==(int(ref['N']),49)
 best=p.max(1);q=p.copy();q[np.arange(n),p.argmax(1)]=-np.inf;second=q.max(1);tied=second==best
 assert tied.sum()==int(ref['ties']);strict=np.where(p<best[:,None],p,-np.inf).max(1);finite=np.isfinite(strict)
 for name,b,mask in [('second',second,np.ones(n,bool)),('second_distinct',strict,finite),('unique_first',second,~tied)]:
  d=b[mask]-fp[mask];ls,g=np.unique(z['y'][mask],return_inverse=True);k=len(ls);N=np.bincount(g);s=np.bincount(g,weights=d);w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);ci=np.quantile(w@s/(w@N),[.025,.975]);out.append([j,name,len(d),b[mask].mean(),fp[mask].mean(),d.mean(),*ci,int((s>0).sum()),k,int((d>0).sum())])
print('DATA2'+json.dumps(out))'''
msg=run('refs='+repr(refs)+'\n'+code,'Verify runner up AP by dropping one maximum');assert 'DATA2' in msg,msg[-200:];rows=json.loads(msg.split('DATA2')[-1]);assert len(rows)==6
for row in rows:
 if row[1]!='unique_first':
  t=next(b for b in base if b['split']==row[0] and b['method']==row[1]);assert int(t['n'])==row[2] and abs(float(t['mAP'])-row[3])<1.e-7
 print(*row)
with (R/'patch_second_paired.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split rank_definition n mAP fp delta lo95 hi95 positive_classes classes beats_fp'.split());w.writerows(rows)
