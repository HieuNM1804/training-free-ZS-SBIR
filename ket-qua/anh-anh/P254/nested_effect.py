from audit import *
words={r['DisplayName'].lower() for r in csv.DictReader(Path('.review/official-openimages-v7-boxable.csv').open(encoding='utf8'))};rows=[['split','group','contrast','n','mAP','change','lo','hi','wins','classes','up','down','p200_diff','empty_diff','top200_over10']]
for k in [0,1]:
 p=A/'nested254a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);v=np.array([q.replace('_',' ').lower()in words for q in m['names']])[y];alt=read(A.parent/'P253/box253a'/str(k))[2];bad=np.abs(alt[:,4,0]-x[:,3,0])>1
 for label,g in [('all',y>=0),('present',v),('absent',~v),('sensitive_excluded',~bad)]:
  for t,i,j in [('cut',2,1),('norm',3,2),('photo',3,5),('all',3,1),('tail',4,1),('query',5,2)]:
   a=x[g,i];b=x[g,j];r=[k+1,label,t,len(a),a[:,0].mean(),*ci(a[:,0]-b[:,0],y[g]),(a[:,1]-b[:,1]).mean(),sum(a[:,1]==0)-sum(b[:,1]==0),int(sum(a[:,1]>5))];rows.append(r)
   if t in ('cut','norm','photo') and label!='sensitive_excluded':print(k+1,label,t,np.round(r[4:10],2))
 print('precision diffs >1 AP',int(sum(bad)),np.mean(alt[:,4,0]-x[:,3,0]),np.mean((alt[:,4,0]-x[:,3,0])[~bad]))
table(A/'nested_effect.csv',rows)
