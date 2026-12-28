from audit import *
rows=[['ext','variant','n','mAP','delta','lo','hi','positive_classes','classes','gross_up','gross_down','changed_gt1','mae']]
for k in (0,1):
 z=np.load(A/f'terms{k}.npz');a=np.load(A.parent/f'P376/{k}.npz');m=json.loads((A.parent/f'P376/encoded{k}.json').read_bytes())
 x=z['x'].astype(float)*100;y=z['y'];assert x.shape==([14179,12694][k],5) and np.isfinite(x).all() and (x>=0).all() and (x<=100.001).all()
 assert np.array_equal(y,a['y']) and str(a['psha'])==str(z['psha']) and str(z['qsha'])==m['qsha'] and z['check'].max()<2e-5
 b,q,p,both,minus=x.T;drift=abs(b-100*a['scores'][:,k,0].astype(float)).mean();assert drift<.001;print('split',k+1,'DD drift',drift)
 for tag,w in [('DD',b),('cap_sketch',q),('cap_photo',p),('cap_both',both),('minus_shared_product',minus),('AP_interaction',None),('photo_loss_over_sketch_loss',None)]:
  d=w-b if w is not None else (both-q-p+b if tag=='AP_interaction' else q-p)
  r=[k+1,tag,len(y),w.mean() if w is not None else '',*ci(d,y),int((abs(d)>1).sum()),abs(d).mean()];rows.append(r);print(tag, np.round(r[4:],5))
table(A/'effects.csv',rows)
