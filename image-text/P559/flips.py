from audit import *
rows=[['ext','condition','n','pair_change','gallery_change','marginal_change','incumbent_repeat','challenger_repeat']]
for k in range(2):
 z=np.load(A/f'winner{k}.npz');r=z['runs'].astype(bool);v=z['values'];g=np.log(v[:,0,0]/v[:,1,0]);d=v[:,0,2]-v[:,1,2];h=v[:,0,3]-v[:,1,3]
 assert np.array_equal(g>0,r[:,0]) and np.array_equal(g+d+h>0,r[:,1])
 for label,m in [('lost',r[:,0]),('fixed',r[:,1])]:
  ix=0 if label=='lost' else 1
  rows.append([k+1,label,int(m.sum()),int(((g[m]+d[m]>0)==r[m,1]).sum()),int((r[m,2]==r[m,1]).sum()),int((r[m,3]==r[m,1]).sum()),v[m,ix,1].mean(),v[m,1-ix,1].mean()]);print(rows[-1])
table(A/'flips.csv',rows)
