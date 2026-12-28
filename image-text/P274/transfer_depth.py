from pathlib import Path
import numpy as np,sys,csv,json
r=Path('ket-qua/anh-anh');sys.path.insert(0,str(r/'P274'));from audit import read,ci,table
rows=[['split','group','n','j1','j2','j4','j8','j16','j32','same32','top_rank','winner_gap']]
for k in (0,1):
 p=r/f'P274/halves274a/{k}'
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);z=np.concatenate([np.load(p/f)['halves']for f,h in json.loads((p/'checksums.json').read_text())])*100; a=z[:,:,5:];o=a.max(2).mean(1);base=z[:,:,1].mean(1);ix=a.argmax(2);cross=lambda z:np.take_along_axis(z,z.argmax(2)[:,::-1,None],axis=2).mean((1,2));gain=cross(a)-base
 for name,cond in [('all',y>=0),('hard',x[:,1,0]<20),('easy',x[:,1,0]>80)]:
  row=[k+1,name,int(cond.sum()),*[cross(a[:,:,:j])[cond].mean() for j in (1,2,4,8,16,32)],o[cond].mean(),np.median(ix[cond]+1),np.mean((np.sort(a,2)[:,:,-1]-np.sort(a,2)[:,:,-2])[cond])];rows.append(row);print(name, np.round(row[3:],2),np.round(ci(gain[cond],y[cond])[:3],2))
if len(rows)>1:table(r/'P274/transfer_depth.csv',rows)
