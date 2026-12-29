from audit import *
rows=[['ext','contrast','mean_log','lo','hi','wins','classes','fold0','fold1']];aps=[['ext','arm','AP','vsDD','lo','hi','wins','classes']];gate=True
for k,h in enumerate(['2cf09abaa95d29b249c32a70d9899ece2b0d7ce27813b62861e6121b282033f4','7ec5e771e24aaa89affec93f8707e1878df50d4b7fcee949accf8c2a0df28a68']):
 p=A/f'p669{k}.npz';assert sha(p)==h;z=np.load(p);o=np.load(A.parent/'P664'/f'p668{k}.npz');a=np.load(A.parent/'P662'/f'b662{k}.npz');assert all(np.array_equal(o[i],z[i]) for i in ['idx','y','folds','names','ap']);assert np.array_equal(z['v'][:2],o['v'][:2]) and np.array_equal(a['v'][:,0,:2],z['official'][[0,3]].T)
 v=z['v'].sum(2);assert np.isfinite(v).all() and v[:,:,0].min()>0
 d=(v[:,:,2:5]-v[:,:,5:8])/v[:,:,0:1];s=d[:,:,0]-d[:,:,2];full,ranks,profile=np.split(s,3);assert abs(full-ranks-profile).max()<1e-8
 for label,x in [('total',full),('word_order',ranks),('profile',profile),('order_minus_profile',ranks-profile)]:
  r=[k+1,label,*ci(x.mean(0),np.arange(x.shape[1]))[:5],*x.mean(1)];rows.append(r);print(*r[:2],np.round(r[2:],5));
  if label=='order_minus_profile':gate &= r[3]>0
 ap=z['official'].astype('f8')*100
 for i,label in enumerate(['DD','profile','word_order','FP']):
  r=[k+1,label,ap[i].mean(),*ci(ap[i]-ap[0],z['y'])[:5]];aps.append(r);print(*r[:2],np.round(r[2:],5))
table(A/'results669.csv',rows);table(A/'map669.csv',aps);print('order gate',gate)
