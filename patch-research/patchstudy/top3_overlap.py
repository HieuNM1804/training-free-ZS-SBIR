from send import run,R
import csv,json
refs=list(csv.DictReader((R/'profile_about.csv').open()))
src='''from pathlib import Path
import numpy as np,json,hashlib
out=[]
for r in refs:
 j=r['split'];f=Path('/content/fp80_b32/patchstudy')/f'profile49_{j}.npz'; assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
 z=np.load(f,allow_pickle=False);ap=z['ap'][:,1:];x=z['x'];n=len(ap);cut=np.partition(ap,-3,axis=1)[:,-3,None];above=ap>cut;equal=ap==cut;need=3-above.sum(1);num=equal.sum(1)
 rr=np.max(abs(np.indices((7,7)).reshape(2,-1)-3),axis=0)
 rank=lambda a:(-a).argsort(1,kind='stable').argsort(1)+1
 for key,mask in [('inner25',rr<=2),('center9',rr<=1),('ink',x[:,1]>=.001),('cos12',rank(x[:,2])<=12),('att12',rank(x[:,0])<=12),('cos3',rank(x[:,2])<=3),('att3',rank(x[:,0])<=3)]:
  sure=(mask&above).sum(1);tie=(mask&equal).sum(1);mean=sure+need*tie/num
  def drawing(b):
   a=np.ones(n)
   for k in range(3):a*=np.where(need>k,np.maximum(b-k,0)/np.maximum(num-k,1),1.)
   return a
  any1=1-(sure==0)*drawing(num-tie);all3=(sure+need==3)*drawing(tie)
  assert np.all(all3<=mean/3+1e-10) and np.all(any1>=mean/3-1e-10)
  out.append([j,key,n,mean.mean()/3,any1.mean(),all3.mean(),mean.mean(),int((need<num).sum())])
print('TRIPLE'+json.dumps(out))'''
msg=run('refs='+repr(refs)+'\n'+src,'Top three overlap with within-image feature ranks');assert 'TRIPLE' in msg,msg[:300];values=json.loads(msg.split('TRIPLE')[-1]);assert len(values)==14
with (R/'top3_overlap.csv').open('w',newline='') as h:
 w=csv.writer(h);w.writerow('split feature n fraction any all count ties'.split());w.writerows(values)
for row in values:print(row)
