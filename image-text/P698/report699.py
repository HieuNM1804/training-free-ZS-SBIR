from audit import *
rows=[['ext','arm','AP','delta','lo','hi','classes_up','classes','gains','losses','improved','lost']];parts=[['ext','event','n','AP_loss_from_100','share_loss','gain_vs_DD','lo','hi']];ok=[]
for k in (0,1):
 z=np.load(A/f'p698{k}.npz');p=np.load(A.parent/'P695'/f'p697{k}.npz');v=z['v']; y=z['y'];a=v[:,0].astype('f8')*100;W=v[:,6:38].astype('f8')*100;top=W[:,0];best=W.max(1);g=np.maximum(0,best-a);rank=W.argmax(1)+1;poor=v[:,6:38].max(1)<=.2
 assert np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']) and np.max(abs(a-p['v'][:,0]*100))<.002
 arms={'DD':a,'top1':top,'head':v[:,4]*100,'tail':v[:,5]*100,'max_single':best,'optional_single':a+g,'optional_swap':a+100*(p['v'][:,:32].max(1)-p['v'][:,0])}
 for tag,x in arms.items():
  d=x-a;r=[k+1,tag,x.mean(),*ci(d,y),int((d>1e-5).sum()),int((d< -1e-5).sum())];rows.append(r);print(k+1,tag,np.round(r[2:6],4),r[-2:]);
  if tag=='optional_single':ok.append(r[3]>4)
 for name,w in [('poor',poor),('useful',~poor),('DD>best',a>best),('DD=best',a==best),('DD<best',a<best),('best1',rank==1),('2to4',(rank>=2)&(rank<=4)),('5to16',(rank>4)&(rank<=16)),('17to32',rank>16)]:
  r=[k+1,name,int(w.sum()),((100-a)*w).mean(),((100-a)*w).sum()/(100-a).sum(),*ci(g*w,y)[:3]];parts.append(r);print(name,int(w.sum()),np.round(r[3:],4))
 assert abs(sum(r[5] for r in parts[-4:])-g.mean())<1e-9
print('gate',ok);table(A/'results699.csv',rows);table(A/'parts699.csv',parts)
