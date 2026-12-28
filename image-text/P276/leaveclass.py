from audit import *
rows=[['split','omit','n','effect','other','total','G_full','G_head','G_minus','G_plus']]
for k in [0,1]:
 p=A/'tail276a'/str(k);m,y,x=read(p);v=np.concatenate([np.load(p/f)['debit']for f,h in json.loads((p/'checksums.json').read_text())]);miss=v[:,0]>0
 a,b,_,_,_,u,w=v[:,2:9].T*100;score=.5*((u-b)+(a-w));d=[]
 for i,name in enumerate(m['names']):
  if not any(miss&(y==i)):continue
  g=miss&(y!=i);row=[k+1,name,int(g.sum()),*[s[g].mean() for s in [score,a-b-score,a-b,a,b,w,u]]];rows.append(row);d.append(row[3:6])
 print(k+1,len(d),np.round(np.array(d).min(0),3),np.round(np.array(d).max(0),3),'name full contribution',score[miss].sum()/len(y))
table(A/'leave_class_out.csv',rows)
