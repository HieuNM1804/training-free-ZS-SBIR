from audit import *
names={'ab580':['CLIP','FP','mean_s','mean_p','mean_both','inner','B'],'d579v':['DD','D_reliability','sham_ranks','variance_ranks'],'d578':['DD','D_reliability','D_class_sham','D_free_sham'],'d575':['DD','D_pair','D_rotate_sources','D_rotate_axes'],'ab576':['CLIP','FP','A','A_shuffle','B','B_reverse','nearest']}
for task,arms in names.items():
 rows=[['ext','variant','ref','mAP','delta','lo','hi','wins','class_total','up','down','P200','first']]
 for k in [0,1]:
  f=A/f'{task}{k}.npz'
  if not f.exists():continue
  with np.load(f)as z:
   v=z['scores']*100.;y=z['y'];ids=z['idx'];assert max(z['checks'])<2e-5 and len(y)==[1000,840][k]
   assert (np.unique(y,return_counts=True)[1]==40).all()
   if task.startswith('d'):
    with np.load(A.parent/f'P574/terms{k}.npz')as ref:
     assert np.array_equal(ids,ref['idx']) and np.array_equal(y,ref['y']);assert abs(v[:,0,0]-100*ref['scores'][:,0,0]).mean()<.1
   def show(j,b):
    r=[k+1,arms[j],arms[b],float(v[:,0,j].mean()),*ci(v[:,0,j].astype('f8')-v[:,0,b],y),*v[:,1:,j].mean(0)]
    rows.append(r);print(*r[:3],np.round(r[3:8],3))
   for j in range(len(arms)):show(j,int(task.startswith('ab')))
   for j,b in ([(1,2),(1,3)] if task.startswith('d') else [(4,6),(5,6),(2,3)] if task=='ab580' else [(2,3),(2,6),(4,5),(4,6)]):show(j,b)
 if len(rows)>1:table(A/(task+'.csv'),rows)
