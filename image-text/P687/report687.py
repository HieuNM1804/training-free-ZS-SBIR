from audit import *
rows=[['ext','cut','term','pp','lo','hi','wins','classes','gross_up','gross_down']];g=[]
for k in (0,1):
 z=np.load(A/f'p687{k}.npz');p=np.load(A.parent/'P683'/f'p683{k}.npz');v=z['v'];y=z['y'];u=p['v'][[0,2],:,:,0];delta=abs(v[[0,3]]-u);print('replay',delta.max(),'order,L1',z['err']);assert np.max(z['err'])<2e-6 and delta.max()<2.e-5 and np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']) and np.isfinite(v).all()
 for j,h in enumerate(['all','200']):
  a,b,c,d=v[:,:,j]*100;rank=.5*(b-a+d-c);mass=.5*(c-a+d-b);assert abs(rank+mass-d+a).max()<1e-9
  print(k+1,h,np.round(v[:,:,j].mean(1)*100,5));base=p['v'][1,:,j,0]*100
  for tag,x in [('rank_only',b-a),('mass_only',c-a),('rank',rank),('mass',mass),('rank-mass',rank-mass),('interaction',a+d-b-c),('rank_P376',b-base),('mass_P376',c-base),('FP',d-a)]:
   r=[k+1,h,tag,*ci(x,y)];rows.append(r);print(tag,np.round(r[3:6],4),r[6]);
   if j and (tag=='rank-mass' or (k and tag=='rank')):g.append(r[5]<0)
table(A/'results687.csv',rows);print('order gate',g)
