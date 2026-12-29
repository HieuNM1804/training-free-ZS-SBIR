from audit import *
rows=[['ext','cut','calibration','subset','term','pp','lo','hi','wins','classes','gross_up','gross_down']]
for k in (0,1):
 z=np.load(A/f'p685{k}.npz');p=np.load(A/f'p683{k}.npz');y=z['y'];v=z['v'];ref=p['v'][[0,2],:,:,:1][:,:,:,0].transpose(1,0,2);err=abs(v[:,:2]-ref).max();print(k+1,'replay',err,'shift',np.median(z['sh'],0));assert err<1e-9 and np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']) and np.isfinite(v).all()
 both=(p['v'][[0,2],:,1,3]>0).all(0)
 for s,h in enumerate(['all','200']):
  for i,name in enumerate(['KD','raw','median','q95','q99']):
   ids=[0,1,2,3] if not i else [4,5,i+5,i+9];a,b,x,w=v[:,ids,s].T*100
   pos=(x-a+b-w)/2;neg=(w-a+b-x)/2;assert np.max(abs(pos+neg-(b-a)))<1e-10
   for group,mask in [('all',np.ones(len(both),bool)),('both',both)]:
    for part,d in [('total',b-a),('positive',pos),('negative',neg),('neg-pos',neg-pos),('interaction',a+b-w-x)]:
     r=[k+1,h,name,group,part,*ci(d*mask,y)];rows.append(r)
     if group=='all' and h=='200' and part in ['positive','negative','neg-pos']:print(k+1,name,part,np.round(r[5:8],4))
table(A/'results685.csv',rows)
