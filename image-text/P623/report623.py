from audit import *
rows=[['subset','loss_coverage','queries','mean_controls','same','other','delta','lo','hi','negative_classes','photo_margin_gap']]
V=np.empty((83,16,5,2,5))
for k in [0,1]:
 z=np.load(A/f'd623{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));V[z['ids']]=z['v']
b=np.random.default_rng(42).integers(83,size=(10000,83));assert np.isfinite(V).all()
for i,name in enumerate(['all','both_right','within_010','within_0025','both_wrong']):
 x=V[:,:,i];n,a,c,m,h=x.sum((1,2)).T;d=100*(a-c);den=n.sum();ci95=np.percentile(d[b].sum(1)/n[b].sum(1),[2.5,97.5]);row=[name,100*den/V[:,:,0,:,0].sum(),(x[...,0]>0).sum(),h.sum()/den,100*a.sum()/den,100*c.sum()/den,d.sum()/den,*ci95,(d<0).sum(),m.sum()/den];print(name,np.round(row[1:],6));rows.append(row)
assert abs(rows[1][4]-61.0032)<.01 and abs(rows[1][5]-67.745)<.01
table(A/'results623.csv',rows)
