from audit import *
variants=['CLIP']+[h+c for h in ['V','D100','D90','C48']for c in ('_11','_00','_01','_10')]+['D90_11_std01','D90_01_std11']
refs=[(A.parent/'P236',[0,1,2,5,6],[0,1,4,6,10]),(A.parent/'P237'/'sensitivity237t',[9,13],[9,29])]
rows=[['split','role','mAP','P','tie','base','mean_delta','lo','hi','positive_classes','classes','gain','loss','P_delta','no_shared_delta']];details=[['split','class','n']+variants]; meta=[]
for k in range(2):
 m,y,x,checks=load(A/'cls238d',k,refs);assert len(x)==[14179,12694][k];meta.append([m,checks]);names=m['names']
 keep=~np.isin(np.array(names)[y],['scissors','tree','wheelchair','windmill'])
 for a,n in enumerate(names):details.append([k+1,n,sum(y==a),*x[y==a,:,0].mean(0)])
 for i,v in enumerate(variants):
  j=(1+4*((i-1)//4) if i<17 else 9) if i else 0
  d=x[:,i,0]-x[:,j,0]; row=[k+1,v,*x[:,i,:].mean(0),variants[j],*ci(d,y),np.mean(x[:,i,1]-x[:,j,1]),d[keep].mean()];rows.append(row)
  print(k+1,v,' '.join('%.4f'%row[l]for l in [2,6,7,8,13,14]))
 for j in [1,5,9,13]:print('interaction',k,variants[j],ci(x[:,j,0]+x[:,j+1,0]-x[:,j+2,0]-x[:,j+3,0],y)[:3])
table(A/'scores.csv',rows);table(A/'classes.csv',details);(A/'verification.json').write_text(json.dumps(meta,indent=1))
