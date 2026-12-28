from audit import *
records=[['split','name','word_id','n','DD','project','difference','contribution','enter','leave','changed_top1','top_lost','top_promoted']]
for k in (0,1):
 a=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P301/{k}.npz');names=json.loads((A.parent/f'P308/{k}encoded.json').read_text())['names'];o=b['h'];h=a['h'];y=a['y'];w=b['w'];v=(a['ap']*100).astype(float);dd,pr=v[0],v[3];assert np.array_equal(y,b['y'])
 for j,name in enumerate(names):
  g=y==j;u=o[g];z=h[g];old=(u==w[j]).any(-1);cur=(z==w[j]).any(-1);chg=u[:,0]!=z[:,0];lost=np.bincount(u[chg,0]);won=np.bincount(z[chg,0]);val=(pr[g]-dd[g]);row=[k+1,name,int(w[j]),g.sum(),dd[g].mean(),pr[g].mean(),val.mean(),val.sum()/len(y),int((cur&~old).sum()),int((old&~cur).sum()),chg.mean(),int(lost.argmax()) if len(lost) else -1,int(won.argmax()) if len(won) else -1];records.append(row)
 for z1 in sorted([z for z in records[1:] if z[0]==k+1],key=lambda a:a[7])[:5]:print(z1[1],z1[2],z1[3],np.round(z1[4:11],3),z1[11:])
table(A/'classes.csv',records)
