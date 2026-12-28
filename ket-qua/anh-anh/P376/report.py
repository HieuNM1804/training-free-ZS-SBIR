from audit import *
rows=[['ext','method','cut','n','mAP','delta','lo','hi','wins','classes','gain','loss','hit1','hit32','enter','out','deep']];terms=[['ext','cut','term','mean','lo','hi','wins','classes','gain','loss']];checks=[]
for k,n in enumerate((14179,12694)):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P249/med249a/{k}');r=z['ranks'];v=z['scores'].astype(float)*100;assert len(y)==n and np.array_equal(y,z['y']) and np.isfinite(v).all()
 meta=json.loads((A/f'encoded{k}.json').read_text());assert m['gallery']==str(z['gallery']) and m['psha']==str(z['psha']) and m['qsha']==meta['qsha'] and m['model']==meta['model'] and m['nq']==n
 dd=v[:,k,0];err=abs(dd-x[:,4,0]);print('check',k+1,err.mean(),err.max(),(err>0).sum());assert err.mean()<.01
 checks.append(dict(ext=k+1,n=n,err_mean=float(err.mean()),err_max=float(err.max()),changed=int((err>0).sum()),features=str(z['gridsha']),gallery=m['gallery'],psha=m['psha'],qsha=m['qsha']))
 for cut in range(2):
  a=v[:,cut];b,c,d,e=a.T;h=(r>0)&(r<=32)
  for j,role in enumerate(['DD','native','natural49','fixed50']):
   u=a[:,j];row=[k+1,role,cut,n,u.mean(),*ci(u-b,y),(r[:,j]==1).sum(),h[:,j].sum(),(h[:,j]&~h[:,0]).sum(),(~h[:,j]&h[:,0]).sum(),(h[:,j]&(r[:,0]>512)).sum()];rows.append(row)
   if cut==k:print(role,np.round(row[4:8],6),*row[-5:])
  for role,u in [('fixed49',b-d),('fixed50',e-c),('query',(b-d+e-c)/2),('drop_cls',(b-e+d-c)/2),('interaction',b-d-e+c),('total',b-c)]:
   out=ci(u,y);terms.append([k+1,cut,role,*out]);
   if cut==k:print(role,np.round(out[:3],5))
table(A/'scores.csv',rows);table(A/'effects.csv',terms);(A/'checks.json').write_text(json.dumps(checks,indent=2))
