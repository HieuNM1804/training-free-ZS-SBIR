from audit import *
rows=[['ext','control','eligible','matched','classes','real','linear','ref_real','ref_linear','interaction_adv','lo','hi']]
counts=[['ext','deep','single','pair','linear','new_pair','new_linear','exclusive','max_drift']]
for k in (0,1):
 p=np.load(A/f'{k}.npz');o=np.load(A.parent/f'P351/{k}.npz');r=p['r'].astype(float);y=p['y'];w=p['w'];i=np.arange(len(y));sh=p['sham']
 assert np.array_equal(p['y'],o['y']) and np.array_equal(w,o['w']) and np.array_equal(r[:,:,0],o['r']) and np.array_equal(r[:,:,1]<=32,o['h'])
 assert np.all(r[:,:,2:3]*21>=r[:,:,3:5]) and np.all((r[:,:,1]<=32)==(r[:,:,2]>0))
 v=100*r[:,:,3:5]/np.maximum(1,21*r[:,:,2:3]);h=r[i,y];deep=(h[:,0]>512)&(w[y]>=0);single=h[:,1]<=32;pair=h[:,5]>0;add=h[:,6]>0
 sets=(deep,deep&single,deep&pair,deep&add,deep&~single&pair,deep&~single&add,deep&~single&pair&~add)
 counts.append([k+1,*[s.sum() for s in sets],p['diff'].max()]);print('counts',counts[-1]);target=i[deep&single]
 for mode in ('same_word','same_sketch'):
  a=[];b=[];lab=[]
  for j in target:
   c=y[j];q=(y!=c)&(r[:,c,0]>512)&(r[:,c,1]==h[j,1])
   if mode=='same_word':
    if not q.any():continue
    z=v[q,c].mean(0)
   else:
    if sh[j,0]==0:continue
    z=100*sh[j,1:]/sh[j,0]
   a.append(v[j,c]);b.append(z);lab.append(c)
  if len(a):
   d=np.array(a)-b;row=[k+1,mode,len(target),len(a),len(set(lab)),*np.mean(a,0),*np.mean(b,0),*ci(d[:,0]-d[:,1],np.array(lab))[:3]];rows.append(row);print(mode,len(target),len(a),np.round(row[5:],4))
  else:print(mode,'no match')
table(A/'evidence.csv',rows);table(A/'coverage.csv',counts)
