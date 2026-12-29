from audit import *
names=['DD','FP','response','no_message','fixed_context']
rows=[['ext','photo','control','AP','delta','lo','hi','wins','classes','gross_up','gross_down']];passed=True
for k,h in enumerate(['8702795c07624222f787938a755043a57a613937651e61af595feccd293bf6f8','fe8cb29d4403661b57ac34d621bdeae8b1056f82fdd1393903f9d18b47079796']):
 p=A/f'b662{k}.npz';assert sha(p)==h
 z=np.load(p);old=np.load(A.parent/'P643'/f'd651{k}.npz');y=z['y'];x=z['v'][:,0,:].astype('f8')*100
 assert np.array_equal(y,old['y']) and np.array_equal(z['idx'],old['idx']) and np.isfinite(x).all()
 e=abs(x[:,:2]-100*old['v'][:,[0,5],0]);assert e.max()<0.002 and max(z['checks'])<2e-5
 print('replay',k+1,e.max(0),'KD',max(z['checks']),'elapsed',z['elapsed'],'peak',z['peak'])
 for i,j in [(0,0),(1,0),(2,0),(3,0),(4,0),(2,1),(2,4)]:
  u=ci(x[:,i]-x[:,j],y);r=[k+1,names[i],names[j],x[:,i].mean(),*u];rows.append(r);print(*r[:3],np.round(r[3:],5))
  if i==2:passed &= u[0] >= (1.5 if j==0 else 0) and u[1]>0
table(A/'results662.csv',rows);print('gate',passed)
