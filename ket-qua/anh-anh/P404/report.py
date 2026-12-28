from audit import *
rows=[['split','n','term','change','lo','hi','contribution','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');p=np.load(A.parent/f'P403/{k}.npz');i=z['idx'];y=z['y'];assert all(np.array_equal(z[j],p[j]) for j in ['idx','mass','ranks','gridsha','psha','gallery','y','w'])
 dd,name,nat,rest=p['scores'][:,k].astype(float).T*100
 shape_D,rank_D,shape_N,rank_N=z['scores'][:,k].astype(float).T*100
 h0=(shape_D-dd+name-rank_D)*.5;h1=(shape_N-rest+nat-rank_N)*.5
 r0=(rank_D-dd+name-shape_D)*.5;r1=(rank_N-rest+nat-shape_N)*.5
 shape=(h0+h1)*.5;rank=(r0+r1)*.5;total=(name-dd+nat-rest)*.5
 assert np.isfinite(shape+rank).all() and abs(shape+rank-total).max()<1e-9
 print('split',k+1,'n',len(i))
 for case,v in [('rank',rank),('shape',shape),('rank-shape',rank-shape),('total',total),('rankDD',r0),('rankN',r1),('shapeDD',h0),('shapeN',h1)]:
  full=np.zeros(len(y));full[i]=v;line=[k+1,len(i),case,*ci(v,y[i])[:3],*ci(full,y)];print(case,np.round(line[3:9],6));rows.append(line)
table(A/'parts.csv',rows)
