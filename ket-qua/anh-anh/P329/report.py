from audit import *
rows=[['split','set','n','dd','axis','promoted','top','demoted','gain','L','H','vs_top','lo','hi','half','hlo','hhi','same']]
for k in (0,1):
 z=np.load(A/f'stable{k}.npz');src=np.load(A.parent/f'P291/source{k}.npz');b=np.load(A.parent/f'P325/{k}.npz');y=z['y'];names=json.loads((A.parent/f'P308/{k}encoded.json').read_text())['names'];w=np.load(A.parent/f'P301/{k}.npz')['w'];assert np.array_equal(y,b['y']) and np.array_equal(y,src['y']) and np.array_equal(z['ap'][:2],b['ap']);x=z['ap'].astype('f8')*100;assert np.isfinite(x).all();d,v,r,t,l=x;h=z['h']
 for tag,g in [('all',y>=0),('missing',w[y]<0),('covered',w[y]>=0)]+[(name,y==i) for i,name in enumerate(names)]:
  by=y if tag in ('all','missing','covered') else src['src'];stat=lambda a:ci(a[g],by[g])[:3];row=[k+1,tag,g.sum(),*x[:,g].mean(1),*stat(r-v),*stat(r-t),*stat(r-(v+d)/2),(h[g,0]==h[g,1]).mean()];rows.append(row)
  if tag in ('songbird','window','skyscraper','all','missing'):print(k+1,tag,np.round(row[2:],4))
table(A/'competition.csv',rows)
