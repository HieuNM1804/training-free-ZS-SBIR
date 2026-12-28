from audit import *
rows=[['split','stratum','sketches','sources','baseline','max','max_minus_baseline','lo','hi','max_minus_sham','lo','hi']]
for k in range(2):
 a=A.parent/'P244'/'loc244a'/str(k);b=A/'rel245a'/str(k)
 if not all((p/'done.json').exists()for p in [a,b]):continue
 m1,y1,x1=read(a);m,y,x=read(b);i1=m1['indices'];i=m['indices'];assert not set(i1)&set(i)
 s=np.load(A.parent/'P236'/str(k)/'source.npz')['src'];seen=np.isin(s[i],s[i1]);print('common photos',k+1,len(set(s[i1])&set(s[i])))
 for label,g in [('all',y>=0),('shared',seen),('distinct',~seen)]:
  r=[k+1,label,int(g.sum()),len(set(s[i][g])),*x[g,1:3,0].mean(0),*ci(x[g,2,0]-x[g,1,0],y[g])[:3],*ci(x[g,2,0]-x[g,4,0],y[g])[:3]];rows.append(r);print(*r[:4],np.round(r[4:],3))
if len(rows)>1:table(A/'source_audit.csv',rows)
