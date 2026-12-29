from audit import *
rows=[['split','scope','contrast','mean_log','lo','hi','wins','classes','fold0','fold1']]
for k,h in enumerate(['665077431c4dae7032b8379f275bf1969e94818a05b6fdb91505ca3594971ee8','ec857139b69b83e0eb0b642c2b10bac30bbbd73925a5837e1396cf0fbabb8a67']):
 p=A/f'p668{k}.npz';assert sha(p)==h;z=np.load(p);o=np.load(A/f'p667{k}.npz');n=z['names'].tolist();assert all(np.array_equal(o[i],z[i]) for i in ['y','idx','ap','names']);assert all(np.array_equal(np.bincount(z['folds'][z['y']==i]),[20,20]) for i in range(len(n)))
 for mode in (['all','without_pair'] if k else ['all']):
  x=z['v'].copy();assert np.isfinite(x).all()
  if mode=='without_pair':x[:,n.index('tree'),n.index('saw')]=0
  u=x.sum(2);assert u[:,:,0].min()>0
  d=(u[:,:,2:5]-u[:,:,5:8])/u[:,:,0:1];c,b,r=d.transpose(2,0,1);f=(c-r)[:2];rev=(c-r)[2:]
  for label,v in [('forward',f),('reverse',rev),('forward_minus_reverse',f-rev),('own_minus_rest',(b-r)[:2]),('confused_minus_own',(c-b)[:2])]:
   row=[k+1,mode,label,*ci(v.mean(0),np.arange(len(n)))[:5],*v.mean(1)];rows.append(row);print(*row[:3],np.round(row[3:],4))
table(A/'results668.csv',rows)
