from audit import *
rows=[['ext','role','KD','direct','KD_minus_direct','lo','hi','mean_ties_KD','mean_ties_direct','max_error','delta_dd_before_kd']]
for k in (0,1):
 z=np.load(A/f'round{k}.npz');ref=np.load(A/f'{k}.npz');assert np.array_equal(z['y'],ref['y']);t=z['ties'];r=z['raw'].astype('f8')*100;y=z['y'];s=ref['scores'][:,k].astype('f8')*100;assert abs(r[:,0]-s).max()<.0002
 for j,role in enumerate(('DD','collision','shuffle','offdiag','column','degree','identity')):
  d=r[:,0,j]-r[:,1,j];row=[k+1,role,*r[:,:,j].mean(0),*ci(d,y)[:3],*t[:,:,j].mean(0),abs(d).max(),(r[:,1,j]-r[:,1,0]).mean()];rows.append(row);print(k+1,role,np.round(row[2:],5))
table(A/'rounding.csv',rows)
