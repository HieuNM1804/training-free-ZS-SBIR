from audit import *
rows=[['split','max_group_drift','max_reconstruction','median_external','q10','q90','cycle_vs_dd','lo','hi','wins','C','up','down']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');y=z['y'];x=z['scores'][:,k,:].astype(float)*100;h=z['hit'];a,b,w=z['gain'].T
 assert max(a.max(),b.max())<1e-5 and np.all((w>=0)&(w<=1)) and np.array_equal(h[:,0],h[:,-1]);row=[k+1,a.max(),b.max(),*np.quantile(w,[.5,.1,.9]),*ci(x[:,4]-x[:,5],y)];rows.append(row);print(row)
table(A/'mechanism.csv',rows)
