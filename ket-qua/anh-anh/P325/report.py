from audit import *
rows=[['split','role','n','top10_pct','hit32','enter','leave','tail_enter','AP','delta','lo','hi','won','classes','DDmaxdiff','reconstr']]
for k in [0,1]:
 z=np.load(A/f'{k}.npz');a=np.load(A.parent/f'P301/{k}.npz');b=np.load(A.parent/f'P316/{k}mass316.npz');y=z['y'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];assert np.array_equal(y,b['y']) and np.array_equal(y,a['y']);w=a['w'][y];dd,axis=z['ap'].astype(float)*100;old=(a['h']==w[:,None]).any(1);err=abs(dd-b['x'][0,:,5]*100).max();print('error',err,z['err']);assert err<.001 and np.isfinite(axis).all()
 for role,h,score in [('DD',a['h'],dd),('axis',z['h'],axis)]:
  hit=(h==w[:,None]).any(1);freq=np.bincount(h.ravel());row=[k+1,role,len(y),100*np.sort(freq)[-10:].sum()/h.size,hit.sum(),(hit&~old).sum(),(old&~hit).sum(),(hit&(r>512)).sum(),score.mean(),*ci(score-dd,y)[:5],err,float(z['err'])];rows.append(row);print(*row)
table(A/'axis.csv',rows)
