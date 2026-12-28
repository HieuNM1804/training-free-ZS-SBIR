from audit import *
rows=[['split','vocab','term','effect','lo','hi','won','classes','up','down']]
for k in range(2):
 flows={}
 for i,key,size in [(241,'pair241a',32875),(243,'oi243a',20931),(253,'box253a',601)]:
  p=A.parent/f'P{i}'/key/str(k)
  if not (p/'done.json').exists():continue
  m,y,x=read(p);b,q,g,d=x[:,1:5,0].T
  flows[size]=dict(sketch=q-b,photo=g-b,coupling=d+b-q-g,both=d-b)
 for a in [601,20931,32875,'601-20931','601-32875']:
  if a not in flows and 601 not in flows:continue
  for t in flows[32875]:
   u=flows[a][t] if a in flows else flows[601][t]-flows[int(a.split('-')[1])][t];row=[k+1,a,t,*ci(u,y)];rows.append(row)
   if a in [601,'601-20931','601-32875']:print(k+1,a,t,np.round(row[3:6],3))
table(A/'factorial.csv',rows)
