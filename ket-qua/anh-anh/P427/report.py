from audit import *
rows=[['split','n','dd_choice','equal','uniform','delta_equal','lo','hi','delta_uniform','lo2','hi2','required','achieved','accuracy_non_ties','gap_check']]
for k in (0,1):
 b=np.load(A.parent/f'P426/{k}.npz');q=np.load(A.parent/f'P301/{k}.npz');idx=b['ix'];y=b['y'];h=q['h'][idx];w=b['w'][:,:,:2];ap=b['ap'].astype(float)*100
 assert np.array_equal(q['y'][idx],y) and len(y)==[3253,3910][k]
 hit=(h[None,:,None,:]==w[:,:,:,None]);assert (hit.sum(3)==1).all()
 order=hit.argmax(3);assert (order[:,:,0]!=order[:,:,1]).all()
 u,v,p=ap[:,:,0],ap[:,:,1],ap[:,:,2];z=np.where(order[:,:,0]<order[:,:,1],u,v);m=np.minimum(u,v);g=abs(u-v);avg=(u+v)/2
 req=(p-m).mean()/g.mean();got=(z-m).mean()/g.mean();check=abs((got-req)*g.mean()-(z-p).mean());assert check<1e-9
 row=[k+1,len(y),z.mean(),p.mean(),avg.mean(),*ci((z-p).mean(0),y)[:3],*ci((z-avg).mean(0),y)[:3],req*100,got*100,(z>m).sum()/(g>0).sum()*100,check];rows.append(row);print(np.round(row,5))
table(A/'choice.csv',rows)
