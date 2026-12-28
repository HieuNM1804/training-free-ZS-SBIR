from audit import *
from math import comb
rows=[['ext','group','n','delta','lo','hi','order','lo','hi','head','lo','hi','tail','lo','hi']];ck=[]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P495/terms{k}.npz');assert all(np.array_equal(a[x],b[x])for x in ('idx','y','qsha','psha'));y=a['y'];v=a['scores'][:,k].astype(float)*100;err=abs(a['scores'][:,:,[0,3]]-b['scores'][:,:,[0,17]]);print('err',err.max());ck.append(float(err.max()));assert err.max()<.0001
 # bit 0 order, 1 mass at rank 1, 2 shape of tail
 v=v[:,[0,1,4,7,6,5,2,3]];d=v[:,7]-v[:,0];z=np.array([sum((v[:,j|i]-v[:,j])/(3*comb(2,bin(j).count('1'))) for j in range(8) if not j&i)for i in [1,2,4]]);assert np.allclose(z.sum(0),d,atol=1e-9)
 r=a['rid'];q=r[:,0]==r[:,1];h=b['hit'][:,0];f=b['hit'][:,17]
 for name,mask in [('all',y>=0),('same1',q),('diff1',~q),('new',~h&f),('kept',h&f),('lost',h&~f),('neither',~h&~f)]:
  row=[k+1,name,mask.sum(),*[w for col in [d,*z] for w in ci(col*mask,y)[:3]]];rows.append(row);print(k+1,name,mask.sum(),np.round(row[3::3],4))
 print('head before,after',r[:,2:6].mean(0))
table(A/'order.csv',rows);(A/'checks.json').write_text(json.dumps(ck))
