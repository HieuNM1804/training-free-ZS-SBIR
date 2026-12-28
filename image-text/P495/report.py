from audit import *
from math import comb
def shap(v):
 z=np.stack([sum((v[:,j|bit]-v[:,j])/(4*comb(3,bin(j).count('1')))for j in range(16)if not j&bit)for bit in (1,2,4,8)],1)
 assert np.allclose(z.sum(1),v[:,15]-v[:,0],atol=1e-8);return z
rows=[['ext','group','n','metric','factor','delta','lo','hi','positive_classes','classes','gain','loss']];checks=[]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');ref=np.load(A.parent/f'P491/terms{k}.npz');prev=np.load(A.parent/f'P494/terms{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');assert all(np.array_equal(a[z],ref[z]) and np.array_equal(a[z],prev[z]) for z in ('idx','y','qsha','psha'));assert np.array_equal(y,a['y'])
 ix=[0,15,16,17];cx=[0,1,3,4];err=abs(a['scores'][:,:,ix]-ref['scores'][:,:,cx]);eg=abs(a['gaps'][:,[0,15]]-prev['gap'][:,:2]);mis=(a['hit'][:,ix]!=ref['hit'][:,cx]).sum();print('check',k,err.max(),eg.max(),mis);checks.append([int(k),float(err.max()),float(eg.max()),int(mis)]);assert err.max()<.00001 and eg.max()<.00001 and not mis
 r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];song=np.array(m['names'])[y]=='songbird';h=a['hit'];assert len(r)==len(y)
 for metric,v in [('ap',100*a['scores'][:,k].astype(float)),('hit',100*h.astype(float)),('margin',a['gaps'].astype(float))]:
  z=shap(v)
  for group,b in [('all',y>=0),('other',~song),('songbird',song),('miss',~h[:,0]),('deep',r>512),('absent',r<1)]:
   if not b.any():continue
   for name,col in zip(['CLS','MLP','bias','norm','total'],[*z.T,v[:,15]-v[:,0]]):
    row=[k+1,group,b.sum(),metric,name,*ci(col[b],y[b])];rows.append(row)
    if metric=='ap' and group in ('all','other','songbird'):print(group,name,np.round(row[5:8],3))
table(A/'shapley.csv',rows);(A/'checks.json').write_text(json.dumps(checks))
