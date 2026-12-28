from audit import *
rows=[['split','group','n','loss','points','lo','hi','fraction_all','fraction_valid','early','mid','late']]
for k in (0,1):
 p=A/'ordinal270a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p); u,v,o=read(A.parent/'P261/word261a'/str(k));assert np.array_equal(y,v) and all(m[a]==u[a] for a in ('model','psha','qsha','gallery','nq','n'))
 d=np.concatenate([np.load(p/f)['debit'] for f,h in json.loads((p/'checksums.json').read_text())])*100;loss=100-x[:,1,0];err=abs(x[:,1,0]-o[:,1,0]);print('error',err.mean(),err.max(),abs(loss-d.sum((1,2))).max());assert err.mean()<.05 and abs(loss-d.sum((1,2))).max()<.00021
 b=np.arange(16);groups={'valid':b,'Qwrong':b[b<8],'Qonly':b[(b>=8)&(b<12)],'QP':b[b>=12],'QPB':b[b>=14],'QPBD':[15],'QbadPgood':b[(b<8)&(b>=4)],'both_bad':b[b<4],'name_tie':[16],'score_tie':[17],'missing':[18],'empty':[19]}
 for name,cols in groups.items():
  z=d[:,:,cols].sum(2);s=z.sum(1);row=[k+1,name,len(y),loss.mean(),*ci(s,y)[:3],s.sum()/loss.sum(),s.sum()/d[:,:,:16].sum(),*z.mean(0)];rows.append(row);print(k+1,name,np.round(row[4:9],3))
if len(rows)>1:table(A/'decomposition.csv',rows)
