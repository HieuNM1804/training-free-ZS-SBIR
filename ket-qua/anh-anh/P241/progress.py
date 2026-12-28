from audit import *
for k in [0,1]:
 p=A/'pair241a'/str(k);files=sorted(p.glob('part*.npz'))
 if not files:continue
 z=np.concatenate([np.load(f)['x']for f in files]);m,y,x=read(A.parent/'P238/cls238d'/str(k));err=z[:,[0,4,5],0]*100-x[:len(z),[0,9,11],0];print(k,len(z),np.round(err.mean(0),5),np.round(abs(err).max(0),3),np.round(z[:,5,4:].mean(0),1));print('AP diagnostic change',np.round(((z[:,:,3]-z[:,:,0])*100).mean(0),3))
