import numpy as np, json,csv,hashlib
from pathlib import Path
lex=json.loads(Path('bank.json').read_text());ch=json.loads(Path('freeze.json').read_text());gen=np.random.default_rng(42)
def ci(d,y=None):
 if y is None:y=np.arange(len(d))
 a=np.bincount(y,weights=d);n=np.bincount(y);ii=gen.integers(len(n),size=(10000,len(n)));return np.percentile(a[ii].sum(1)/n[ii].sum(1),[2.5,97.5]).tolist()
def write(f,rows):
 with open(f+'.csv','w',newline='')as file:csv.writer(file).writerows(rows)
R=[['split','name','n','default','all_long','self_long','others_long','self_shap','others_shap','interaction','frozen','gain','low','hi','generic','both_sets','else_gain','wins','losses','photo','sketch']];Q=[['split','term','condition','AP','top1sketch','sketch_median_rank','P_target','P_rival','top1truephoto','top1wrongphoto','AP_same_sketch_top1','n_same']];A=[['split','condition','queries','mAP','delta','lo','hi','P200','delta_target_classes','delta_remaining']]
for k in range(2):
 z=np.load(f'p806{k}.npz');b=np.load(f'../P720/fresh{k}.npz');q=np.load(f'p805{k}.npz');a=z['ap'].astype(float)*100;y=z['y'];C=z['classes'].tolist();ii=z['words'];n=len(y);det=z['detail'];t=z['top'];pc=z['pc'];assert z['code']==hashlib.sha256(Path('p806.py').read_bytes()).hexdigest();assert np.array_equal(b['idx'],z['idx']) and np.array_equal(b['y'],y) and not np.intersect1d(q['idx'],z['idx']).size;assert z['checks'].max()<.00005
 targets=np.isin(y,[C.index(w) for w in lex if w in C]);print(k,n,C,'max check',max(z['checks']))
 for m,r in [(0,'default'),(1,'all_long'),(-2,'joint'),(-1,'generic')]:
  d=a[:,m]-a[:,0];A.append([k+1,r,n,a[:,m].mean(),d.mean(),*ci(d,y),z['hits'][:,m].mean()/2,d[targets].mean(),d[~targets].mean()]);print(r,np.round(A[-1][3:],3))
 assert b['sources']==n and b['overlap']==0
 prev=np.load(f'../P720/p721{k}.npz');print('prev',prev['names'][:6],np.max(abs(prev['ap'][:,0]*100-a[:,0])),np.mean(abs(prev['ap'][:,0]*100-a[:,0])))
 for j,w in enumerate(lex):
  if w not in C:continue
  cl=C.index(w);mask=y==cl;nm=mask.sum();one=2+4*j;sel=[0,1,one,one+1,one+2,one+3,-2];S,L,T,O,F,G,J=a[mask][:,sel].mean(0);selfpart=(T-S+L-O)/2;otherpart=(O-S+L-T)/2;inter=L-T-O+S;d=a[:,one+2]-a[:,0];assert abs(selfpart+otherpart-L+S)<1e-6
  row=[k+1,w,nm,S,L,T,O,selfpart,otherpart,inter,F,F-S,*ci(d[mask]),G,J,d[~mask].mean(),(d[mask]>0).sum(),(d[mask]<0).sum(),lex[w][1][0 if not ch[j] else 2+(ch[j]-1)//3]];row[-1]=lex[w][1][2+(ch[j]-1)//3 if ch[j] and (ch[j]-1)%3!=0 else 0];row.append(lex[w][0][2+(ch[j]-1)//3 if ch[j] and (ch[j]-1)%3!=1 else 0]);R.append(row);print(w,nm,np.round(row[3:5]+row[10:15],3),*row[-2:]);
  for u,r in zip(sel,['default','all_long','self_long','others_long','chosen','generic','joint']):
   rr=det[mask,u];tp=pc[cl,j,u];fp=pc[:,j,u].sum()-tp;keep=mask&(t[:,u]==t[:,0]);Q.append([k+1,w,r,a[mask,u].mean(),(t[mask,u]==ii[j]).sum(),np.median(rr[:,0]),*rr[:,1:3].mean(0),tp,fp,(a[keep,u]-a[keep,0]).mean() if keep.any() else None,keep.sum()])
write('decomposition',R);write('response',Q);write('joint',A)
