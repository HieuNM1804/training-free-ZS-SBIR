from audit import *
K=200
H=sum(1/i for i in range(1,K+1))
def random_ap(n):return np.where(n>0,(H+(n-1)*(K-H)/(K-1))/K,0.)
assert abs(random_ap(200)-1)<1e-12 and random_ap(0)==0
rows=[['ext','method','stat','base','value','delta','lo','hi','wins','classes','up','down']]
for k in range(2):
 z=np.load(A/f'ab595{k}.npz');y=z['y'];v=z['scores' if k else 'other'].astype('f8');ap,pr,first=v.transpose(1,0,2)
 n=(pr*K).round();assert abs(n-pr*K).max()<1e-5 and (ap[n==0]==0).all()
 expected=random_ap(n);excess=ap-expected
 for j in [1,2,3]:
  name=z['comb'][j];parts=[]
  for stat,x in [('n',n),('P200',100*pr),('hit1',100*first),('ap200',100*ap),('count',100*expected),('order',100*excess)]:
   a=x[:,0];b=x[:,j];d=b-a
   item=[k+1,name,stat,a.mean(),b.mean(),*ci(d,y)];rows.append(item);parts.append(d)
   print(*item[:3],np.round(item[3:8],3))
  assert np.max(np.abs(parts[3]-parts[4]-parts[5]))<1e-9
table(A/'counts.csv',rows)
