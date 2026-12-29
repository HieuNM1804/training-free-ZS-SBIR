from audit import *
rows=[['split','selection','variant','metric','n','base','after','delta','lo','hi','wins','nc']];checks=[]
for k in (0,1):
 z=np.load(f'p737{k}.npz');o=np.load(f'p734{k}.npz');p=np.load(f'../P376/{k}.npz');ids=np.r_[z['idx'],z['extra']];y=z['y'];v=z['v'].astype(float)*100;assert all(np.array_equal(z[x],o[x])for x in ('idx','extra','model','gallery','psha','qsha','y'));assert np.isfinite(v).all() and np.array_equal(y,p['y'][ids]);e=abs(v[:,[0,5],0]-100*o['scores'][:,k,:2]);checks.append([k+1,e.mean(),e.max(),z['checks'].max()]);print('replay',checks[-1]);assert e.mean()<.01
 m=p['scores'][ids,:2][:,:,[0,1,3]].max((1,2))<.5;pilot=np.arange(len(y))<len(z['idx']);assert m.sum()==[345,377][k]
 for label,g in [('all',y>=0),('other3',m),('pilot',m&pilot),('repeat',m&~pilot),('rest',~m)]:
  for j,n in enumerate(['base','drop1','drop2','norm1','norm2','cos']):
   if not j:continue
   for l,key in enumerate(['AP','pair','sameclass','largest','overlap','P200','more_than_half','extra_vs_second']):
    if l>=6 and j!=1:continue
    if l<6:a,b=v[g,0,l],v[g,j,l]
    elif l==6:a,b=v[g,1,1],(v[g,0,1]+v[g,5,1])/2
    else:a,b=v[g,1,1],v[g,2,1]
    row=[k+1,label,n,key,int(g.sum()),a.mean(),b.mean(),*ci(b-a,y[g])[:5]];rows.append(row)
    if (label in ('all','other3','repeat','rest') and j==1 and l in (0,1,2,4,6,7))or(label=='other3' and j in (2,3)and l in (0,1)):print(*row[:5],np.round(row[5:10],3))
table(A/'intervention737.csv',rows);table(A/'verify737.csv',[['split','mean','max','kd'],*checks])
