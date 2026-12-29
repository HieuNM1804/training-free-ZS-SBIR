from audit import *
rows=[['split','sample','change','n','baseAP','nextAP','lost','lo','hi','bound']]
for k in (0,1):
 z=np.load(f'p729{k}.npz');v=z['v'].astype('f8');n=len(z['idx']);o=np.load(f'../P376/{k}.npz');assert len(o['y'])==[14179,12694][k];p=o['scores'].astype('f8');assert np.all((p[:,1]==0)==(p[:,2]==0));print('official',k+1,p[:,k].mean(0)*100)
 for group,A,B,H,J,y in [('pilot',v[:n,0],v[:n,3],v[:n,10],v[:n,13],z['y'][:n]),('repeat',v[n:,0],v[n:,3],v[n:,10],v[n:,13],z['y'][n:]),('DD_to_P376',p[:,k,0],p[:,k,2],p[:,2,0],p[:,2,2],o['y'])]:
  assert np.isfinite(A).all() and np.isfinite(B).all();low=(H==0);new=(J==0);print(group,'n',len(y),'zero before after',low.sum(),new.sum(),'mean AP',round(100*B.mean(),5));total=0
  for m,ix in [('lostall',~low&new),('recovered',low&~new),('bothzero',low&new),('bothhit',~low&~new),('after_nohit',new),('anychange',new!=low)]:
   d=(A-B)*100*ix;bound=100*((1-B)*ix).mean();s=[k+1,group,m,ix.sum(),*(100*x[ix].mean() if ix.any()else None for x in (A,B)),*ci(d,y)[:3],bound];rows.append(s)
   if m in ['lostall','recovered','bothzero','bothhit']:total+=s[6]
   if m in ['after_nohit','anychange','bothhit']:print(m,ix.sum(),np.round(s[6:],4))
  assert abs(total-100*(A-B).mean())<1e-6
 if k:
  for i in (0,1,2,3):
   m=p[:,2,i]==0;print(i,m.sum(),100*m.mean(),p[m,0,i].mean()*100)
table(Path(__file__).resolve().parent/'transitions730.csv',rows)

