from audit import *
rows=[['ext','effect','gap','lo','hi','positive','classes','gain','loss']]
for k,n in enumerate((14179,12694)):
 z=np.load(A/f'{k}.npz');y=z['y'];s=z['scores'].astype(float)*100;r=z['ranks'];assert len(y)==n
 m,yy,x=read(A.parent/f'P249/med249a/{k}');assert np.array_equal(y,yy)
 q,nat,ar,f=s.transpose(2,0,1);drop=(q-f+ar-nat)/2
 a=ar-q;h=(r>0)&(r<=32);new=h[:,2]&~h[:,0];lost=h[:,0]&~h[:,2];deep=r[:,0]>512
 for name,d in [('AR_vs_P249',ar[:,k]-x[:,4,0]),('AR_vs_native',ar[:,k]-nat[:,k]),('AR_vs_DD_at200_minus_all',a[:,1]-a[:,0]),('drop_all_minus_200',drop[:,0]-drop[:,1]),('gain_new',a[:,k]*new),('loss_exits',a[:,k]*lost),('same_hit_bit',a[:,k]*(~new&~lost)),('deep_contrib',a[:,k]*deep),('hit32_delta',100*(h[:,2].astype(float)-h[:,0]))]:
  out=ci(d,y);rows.append([k+1,name,*out]);print(k+1,name,np.round(out[:3],5))
 print('counts',new.sum(),lost.sum(),deep.sum(),(deep&new).sum())
 assert np.allclose(a[:,k],a[:,k]*new+a[:,k]*lost+a[:,k]*(~new&~lost))
table(A/'sensitivity.csv',rows)
