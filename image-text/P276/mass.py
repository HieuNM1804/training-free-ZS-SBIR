from audit import *
rows=[['split','group','n','median_head_mass','above_50','gain_all','gain_no_name','share_recovered','unique_name']]
for k in (0,1):
 p=A/f'tail276a/{k}';m,y,x=read(p);d=np.concatenate([np.load(p/f)['debit'] for f,h in json.loads((p/'checksums.json').read_text())]);miss=d[:,0]>0;full,top,near,far,rand,plus,minus=100*d[:,2:9].T
 for role,mask in [('miss',miss),('weak',miss&(d[:,1]<.5)),('strong',miss&(d[:,1]>=.5))]:
  if not mask.any():continue
  g=lambda z:z[mask].mean();rows.append([k+1,role,mask.sum(),np.median(d[mask,1]),g(d[:,1]>.5),g(full-top),g(minus-top),g(plus-top)/g(full-top),g(full-minus)])
print([(v[0],v[1],int(v[2]),np.round(v[3:],2).tolist())for v in rows[1:]]);table(A/'mass.csv',rows)
