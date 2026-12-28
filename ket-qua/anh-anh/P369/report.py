from audit import *
rows=[['ext','subset','arm','effect','n','dAP','lo','hi','positive','classes','wins','losses']];geom=[['ext','arm','valid','max_error','logit_sd','top32_err']]
for k in range(2):
 z=np.load(A/f'{k}.npz');v=z['values'].astype(float);y=z['y'];diag=z['diag'];w=z['w'];prev=np.load(A.parent/f'P354/{k}.npz');sel=np.load(A.parent/f'P353/{k}.npz')
 assert np.array_equal(y,prev['y']) and np.array_equal(z['choices'][:,0],sel['chosen'][:,1:]);absdiff=abs(v[:,0,:,:2]-prev['values'][:,:,0,:2]).max()*100;print('err',absdiff);assert absdiff<.001
 assert diag[:,:,1].max()<2e-5 and diag[:,3,-1].max()<.0001
 m,_,_=read(A.parent/f'P350/residual350a/{k}');rank=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];assert np.array_equal(w<0,rank<=0)
 a=v.mean(2)*100;effects=a[:,:,1:]-a[:,:,:1]
 for j,arm in enumerate(['real','reflect','rotate','preserve32']):
  geom.append([k+1,arm,diag[:,j,0].mean(),diag[:,j,1].max(),diag[:,j,2].mean(),diag[:,j,3].max()]);print(arm,np.round(geom[-1][2:],6))
  for nm,mask in [('covered',w>=0),('deep',rank>512),('all',y>=0),('missing',w<0)]:
   for source,rr in [('effect',effects[:,j]),('vs',effects[:,0]-effects[:,j])]:
    for h,lab in enumerate(['order','free','meanok','uniform']):
     val=ci(rr[mask,h],y[mask]);rows.append([k+1,nm,arm,source+'_'+lab,mask.sum(),*val]);
     if nm=='covered' and (lab=='order' or (lab in ['free','uniform'] and source=='effect')):print(k+1,arm,source,lab,np.round(val[:3],4))
table(A/'effects.csv',rows);table(A/'geometry.csv',geom)
