from audit import *
for k in range(2):
 p=A/'cls238d'/str(k);z=np.concatenate([np.load(f)['x']for f in sorted(p.glob('part*.npz'))]).astype('f8')*100
 if not (p/'done.json').exists():print('n',len(z));continue
 m,y,x,r=load(A/'cls238d',k,[(A.parent/'P236',[0,1,2,5,6],[0,1,4,6,10]),(A.parent/'P237'/'sensitivity237t',[9,13],[9,29])]);print('AP',np.round(x[:,:,0].mean(0),4));print('delta CI',ci(x[:,11,0]-x[:,9,0],y));
