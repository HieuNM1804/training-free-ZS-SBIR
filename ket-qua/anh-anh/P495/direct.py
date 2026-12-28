from audit import *
rows=[['ext','mask','mAP','delta','lo','hi','positive_classes','classes','gain','loss','new','lost']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');m,y,_=read(A.parent/f'P350/residual350a/{k}');v=a['scores'][:,k].astype(float)*100;h=a['hit'];print('ext',k+1)
 for j in range(v.shape[1]):
  row=[k+1,j,v[:,j].mean(),*ci(v[:,j]-v[:,0],y),(~h[:,0]&h[:,j]).sum(),(h[:,0]&~h[:,j]).sum()];rows.append(row)
  if j in [0,2,7,8,10,15,17]:print(j,np.round(row[2:6],3),int(row[-2]),int(row[-1]))
 print('biggest mAP losses removing MLP normalized', sorted([(round((v[y==j,17]-v[y==j,0]).mean(),3),s) for j,s in enumerate(m['names'])])[:4]);print('rank',h[:,0].sum(),h[:,17].sum())
table(A/'direct.csv',rows)
