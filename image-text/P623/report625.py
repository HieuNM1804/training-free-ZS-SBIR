from audit import *
x=np.empty((83,4,3))
for k in [0,1]:
 z=np.load(A/f'd624{k}.npz');assert np.array_equal(z['ids'],np.arange(k,83,2));x[z['ids']]=z['v']
b=np.random.default_rng(42).integers(83,size=(10000,83))
def std(x):return x[...,0]/np.sqrt(x[...,1]*x[...,2])
rows=[['test','source','control','delta','lo','hi']]
for n,y,s in [('pool',std(x.mean(0)),std(x[b].mean(1))),('macro',std(x).mean(0),std(x)[b].mean(1))]:
 z=s[:,2]-s[:,3];rows.append([n,y[2],y[3],y[2]-y[3],*np.percentile(z,[2.5,97.5])]);print(n,np.round(rows[-1][1:],7))
print('share',1-x[:,1,0].sum()/x[:,0,0].sum());table(A/'results625.csv',rows)
