from audit import *
rows=[['ext','group','n','base','no_mlp','contribution','lo','hi','positive_classes','classes','gain','loss']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');y=a['y'];s=a['scores'][:,k].astype(float)*100;h=a['hit'];before=h[:,0];after=h[:,17];da=s[:,17]-s[:,0];ds=0
 for name,b in [('new',~before&after),('lost',before&~after),('kept',before&after),('neither',~before&~after)]:
  row=[k+1,name,int(b.sum()),*s[b][:,[0,17]].mean(0),*ci(b*da,y)];rows.append(row);ds+=row[5];print(k+1,name,int(b.sum()),np.round(row[3:8],3))
 assert abs(ds-da.mean())<1e-10
table(A/'hits.csv',rows)
