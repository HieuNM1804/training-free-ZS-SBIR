from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=d/'role_bridge.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()=='8631b1dc10ff75a56fd48b8b086b7865315770a3772adf3a675495830c3e7cdc'
a=np.load(f)['a'].reshape(24,2,25,3);n=a[0,1,:,0];assert n.sum()==14179 and np.all(a[:,1,:,0]==n)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
y=100*(w@a[:,0,:,0].T)/(w@n)[:,None];diff=y-y[:,3:4];s=diff[1:].std(0,ddof=1);ok=s>0;assert ok.sum()==23
u=np.abs((diff[1:,ok]-diff[0,ok])/s[ok]);c=np.quantile(u.max(1),.95)
names=[i+j+k for i in 'NHD' for j in ['z','cos'] for k in ['00','01','10','11']]
print('band multiplier',c,'mAP d 95% paired 95% simultaneous wins')
for j in np.argsort(-y[0]):
 b=diff[0,j];t=c*s[j];v=np.quantile(diff[1:,j],[.025,.975]);print(names[j],np.round([y[0,j],b,*v,b-t,b+t],5),int((a[j,0,:,0]>a[3,0,:,0]).sum()))
