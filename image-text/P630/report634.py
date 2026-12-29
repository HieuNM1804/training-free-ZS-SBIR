from audit import *
rows=[['ext','condition','AP','diffDD','lo','hi','abs_diff_direct','max_diff_direct','max_score_err','time_all_ms','peak_bytes']]
for k in [0,1]:
 z=np.load(A/f'd634{k}.npz');old=np.load(A/f'd630{k}.npz');v=z['scores'][:,0].astype(float)*100;y=z['y'];assert np.array_equal(z['idx'],old['idx']) and np.array_equal(y,old['y']) and np.array_equal(z['scores'][:,:,0],old['scores'][:,:,0]);assert max(z['checks'])<2e-5
 print('ratio',z['ratio']);err=z['z'][:,0].max();assert err<2e-5
 for i,n in enumerate(['DD','direct','formula','photo_factor']):
  d=np.abs(v[:,i]-v[:,1]);r=[k+1,n,v[:,i].mean(),*ci(v[:,i]-v[:,0],y)[:3],d.mean(),d.max(),err,z['ms'].item(),z['peak'].item()];rows.append(r);print(k+1,n,np.round(r[2:],8))
table(A/'results634.csv',rows)
