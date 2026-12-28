from audit import *
rows=[['ext','scope','n','dd','upper','delta','lo','hi','slack','gain_req_pct','sufficient_other_min']]
for k in range(2):
 z=np.load(A/f'{k}.npz');y=z['y'];w=z['w'];r=z['ranks'];U=z['diag'][:,0]*100;D=z['scores'][:,k,0].astype(float)*100
 assert np.array_equal((r>0).all(1),w>=0);assert np.all(U>=D-0.0001)
 for label,m in [('all',np.ones(len(D),bool)),('miss32',(r>32).all(1)),('miss512',(r>512).all(1)),('miss32DD',r[:,0]>32),('miss32_or_absent',(r>32).all(1)|(w<0)),('rest',~(r>32).all(1))]:
  # Mathematical AP cap with fixed DD elsewhere. Preserve roundoff headroom separately.
  b=(U-D)*m;u=np.where(m,U,D).mean();req=80-D.mean();out=[k+1,label,int(m.sum()),D.mean(),u,*ci(b,y)[:3],u-80,100*req/b.mean(),max(0,80-u)]
  rows.append(out);print(k+1,label,int(m.sum()),np.round(out[3:],6))
 assert abs(rows[-1][5]+rows[-5][5]-rows[-6][5])<1e-9
table(A/'scope.csv',rows)
