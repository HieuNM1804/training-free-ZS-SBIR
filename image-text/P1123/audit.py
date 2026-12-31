from pathlib import Path as P
import csv,json,numpy as np,sys,hashlib
visual_dir=P(sys.argv[1]) if len(sys.argv)>1 else P(__file__).resolve().parents[2]/'visual-2/V114/full1' 
D=P(__file__).resolve().parent
rows=[];pairs=[];totals=[];p200=['split,below50,n,wrong_pct']
for i in [1,2]:
 a=np.load(D.parent/f'P1052/p1052{i-1}.npz');b=np.load(D.parent/f'P1111/words{i}.npz');c=np.load(D.parent/f'P1095/words{i}.npz')
 y=a['y'];u=b['y'];w=b['w'];A=a['ap'][:,0,23].astype(float)*100;Q=a['precision'][:,23].astype(float)*100
 np.testing.assert_array_equal(u,y[b['idx']]);np.testing.assert_array_equal(b['idx'],c['idx']);np.testing.assert_array_equal(b['src'],c['src']);assert len(set(b['src']))==len(u) and np.all(np.bincount(u)==40)
 key=np.where(w>=0,b['sketch'][:,2],-np.inf).argmax(1);err=100-c['auc'][:,:,:,3].mean(0,dtype=float)
 names=[row['name']for row in csv.DictReader((D/'names.csv').open())if int(row['split'])==i];assert len(names)==len(w)
 assert np.all(np.bincount(y)==[int(row['n']) for row in csv.DictReader((D/'names.csv').open()) if int(row['split'])==i])
 folder=visual_dir/f'split{i}';f=folder/f'{len(y):05d}.npz'
 assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads(f.with_suffix('.json').read_bytes())['sha']
 assert names==json.loads((folder/'check.json').read_bytes())['names']
 fp=np.load(f);np.testing.assert_array_equal(fp['label'],y);assert fp['modes'][1]=='FP'
 FP=fp['metrics'][:,1,2*(i-1)].astype(float)*100
 assert abs(FP.mean()-[69.159,64.692][i-1])<.001
 assert np.all(c['err']<2e-6) and np.all(b['err']<2e-6)
 means=np.bincount(y,weights=A)/np.bincount(y);low=means[y]<50
 elig=(w[u]>=0);fails=(key!=u)&elig
 for k in means.argsort():
  j=y==k;m=u==k;z=names[k];win=err[m].mean(0);win[k]=-1;r=win.argmax()
  t=np.bincount(key[m&fails],minlength=len(w));h=t.argmax()
  rows.append([i,z,j.sum(),means[k],Q[j].mean(),100*(A[j]<50).mean(),100*(100-A[j]).sum()/(100-A).sum(),t.sum() if w[k]>=0 else '',names[h] if t.sum() else '',t[h] if t.sum() else '',names[r],win[r],FP[j].mean()])
  for l in range(len(w)):
   if k!=l:pairs.append([i,z,names[l],win[l],t[l] if w[k]>=0 and w[l]>=0 else ''])
  if means[k]<66:print(*[round(float(x),3) if not isinstance(x,str) else x for x in rows[-1]])
 print('error comparison, mapped names only')
 for m in (means[u]<50,means[u]>=50):print(int(sum(m&fails)),int(sum(m&elig)))
 print('classes under 50 for FP',[(names[k],round(float(FP[y==k].mean()),2)) for k in range(len(w)) if FP[y==k].mean()<50])
 print('P376 mean if low perfect',A.mean()+(100-A[low]).sum()/len(y))
 hits=Q*2;assert np.max(np.abs(hits-np.rint(hits)))<1e-4
 for mask,label in [(low,True),(~low,False)]:
  wrong=100*(1-np.rint(hits[mask]).mean()/200)
  p200.append(f'{i},{label},{mask.sum()},{wrong:.6f}')
 totals.append([i,len(y),A.mean(),low.sum(),low.mean()*100,100*(100-A[low]).sum()/(100-A).sum(),(100-A[low]).sum()/len(y),((A<50)&low).sum(),(A<50).sum(),(fails&(means[u]<50)).sum(),fails.sum()]);print('total',*totals[-1]);assert abs(A.mean()-[76.442,75.322][i-1])<.001
for file,data,header in [('classes',rows,'split name n mAP p200 pct_AP_below50 loss_share_pct name_errors_of_40 top_wrong_name top_name_count strongest_pair avg_wrong_win_pct fp_mAP'),('pairs',pairs,'split query_class photo_class wrong_win_pct name_errors_of_40'),('totals',totals,'split n mAP n_low share_pct loss_share_pct max_recoverable_points weak_in_low all_weak name_errors_in_low total_name_errors')]:
 with (D/(file+'.csv')).open('w',newline='')as f:
  t=csv.writer(f);t.writerow(header.split());t.writerows(data)

(D/'p200.csv').write_text('\n'.join(p200)+'\n',encoding='utf8')
