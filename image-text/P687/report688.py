from audit import *
rows=[['ext','cut','intervention','group','pp','lo','hi','wins','classes','gross_up','gross_down']];passed=[]
for k in (0,1):
 z=np.load(A/f'p688{k}.npz');o=np.load(A/f'p687{k}.npz');v=z['v'];y=z['y'];delta=abs(v[:,:,0]-o['v']).max();assert delta<2e-5 and np.array_equal(y,o['y']) and np.array_equal(z['idx'],o['idx']) and z['d'].sum()==z['rng'].sum() and np.isfinite(v).all() and z['err'].max()<2e-6
 print(k+1,'different',z['d'].sum(),len(z['d']),z['d'].mean(),'replay',delta)
 for j,cut in enumerate(['all','200']):
  for h,label in enumerate(['order','spectrum','FP'],1):
   a=v[0,:,0,j]*100;b,c,d,e,f=v[h,:,:,j].T*100
   change=(b-a+c-d)/2;ctrl=(b-a+e-f)/2
   for tag,x in [('disagree',change),('agree',b-a-change),('random',ctrl),('excess',change-ctrl),('dis_only',c-a),('agree_only',d-a),('interact',a+b-c-d)]:
    r=[k+1,cut,label,tag,*ci(x,y)];rows.append(r)
    if label=='FP' or (j and tag=='excess'):print(*r[:4],np.round(r[4:7],4),r[7])
    if label=='FP' and j and (tag=='excess' or (k and tag=='disagree')):passed.append(r[6]<0)
table(A/'results688.csv',rows);print('gate',passed)
