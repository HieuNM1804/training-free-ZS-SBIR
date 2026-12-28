from audit import *
rows=[['ext','role','n','hit','delta','lo','hi','vs_perm','lo_perm','hi_perm']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');q=np.load(A.parent/f'P376/{k}.npz');r=q['ranks'][m['indices']];assert np.array_equal(y,q['y'][m['indices']]);mask=(r>512).all(1);a=z['scores'][:,k].astype(float)*100;h=z['hit']
 for j,role in enumerate(['DD','invariant','perm','gauss','opposite','same']):
  rr=[k+1,role,int(mask.sum()),int(h[mask,j].sum()),*ci((a[:,j]-a[:,0])[mask],y[mask])[:3],*ci((a[:,j]-a[:,4])[mask],y[mask])[:3]];rows.append(rr);print(k+1,role,np.round(rr[2:7],3))
table(A/'deep.csv',rows)
