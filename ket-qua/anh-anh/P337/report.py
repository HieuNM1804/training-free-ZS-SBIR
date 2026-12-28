from audit import *
rows=[['split','role','n','AP','delta','L','H','hit32','enter','leave','deep','retained','same_sign','dd_tie','ax_sd','mean_ax','norm_sd']]
for k in [0,1]:
 z=np.load(A/f'fixed{k}.npz');ref=np.load(A.parent/f'P330/{k}.npz');w=np.load(A.parent/f'P301/{k}.npz')['w'][z['y']];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];y=z['y'];x=z['ap'].astype('f8')*100
 assert np.array_equal(y,ref['y']) and np.all(z['perm']!=np.arange(len(y))) and np.array_equal(np.sort(z['perm']),np.arange(len(y)))
 print('DD and original max diff',np.max(abs(x[:2]-ref['ap'][:2].astype(float)*100),axis=1));assert np.array_equal(z['ap'][:2],ref['ap'][:2])
 h=(z['h'].astype('i4')==w[None,:,None]).any(-1);old=(r>0)&(r<=32);new=h[0]&~old
 for j,tag in enumerate(['paired','permuted','mean']):
  row=[k+1,tag,len(y),x[1+j].mean(),*ci(x[1]-x[j+1],y)[:3],h[j].sum(),(h[j]&~old).sum(),(~h[j]&old).sum(),(h[j]&(r>512)).sum(),h[j,new].mean(),(np.sign(x[1]-x[0])==np.sign(x[1+j]-x[0])).mean(),(x[j+1]==x[0]).mean(),z['value'].std(),z['value'].mean(),z['scale'].std()];rows.append(row);print(*[round(float(v),4) if isinstance(v,(np.floating,float)) else v for v in row])
table(A/'paired.csv',rows)
