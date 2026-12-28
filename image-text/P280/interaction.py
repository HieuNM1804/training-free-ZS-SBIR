from audit import *
rows=[['split','metric','contrast','effect','lo','hi','n_won','classes','gain','loss']]
for k in (0,1):
 p=A/f'cut280a/{k}'
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);b,v,u=read(A.parent/f'P276/tail276a/{k}');assert np.array_equal(y,v) and all(m[t]==b[t]for t in ('psha','qsha','indices','gallery','model'))
 for t,c in [('kd',0),('raw',3)]:
  full,q,p0,both,norm,bn=x[:,1:,c].T
  for n,z in [('add_q',full-q),('add_p',full-p0),('joint',full-q-p0+both),('norm_p',norm-p0),('norm_both',bn-both),('both_to_full',full-both),('replay',full-u[:,1,c])]:
   rows.append([k+1,t,n,*ci(z,y)])
   if t=='kd':print(k+1,n,np.round(rows[-1][3:6],4))
if len(rows)>1:table(A/'interaction.csv',rows)
