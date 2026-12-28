from audit import *
words={r['DisplayName'].lower() for r in csv.DictReader(Path('.review/official-openimages-v7-boxable.csv').open(encoding='utf8'))};rows=[['split','coverage','source','n','native','Q','P','QP','delta','lo','hi','won','C','up','down']]
for k in range(2):
 if not (A/'box253a'/str(k)/'done.json').exists():continue
 for n,key in [(253,'box253a'),(243,'oi243a'),(241,'pair241a')]:
  m,y,x=read(A.parent/f'P{n}'/key/str(k));v=np.array([q.replace('_',' ').lower()in words for q in m['names']])[y]
  for label,z in [('all',y>=0),('covered',v),('absent',~v)]:
   r=x[z,1:5,0];row=[k+1,label,n,r.shape[0],*r.mean(0),*ci(r[:,3]-r[:,0],y[z])];rows.append(row);print(*row[:4],np.round(row[4:11],2))
table(A/'interaction.csv',rows)
