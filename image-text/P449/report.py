from audit import *
for fn in ('locked.json','locked2.json'):
 for f,h in json.loads((A/fn).read_text()).items():assert sha(A/f)==h
rows=[['split','match','n','test','value','lo','hi','wins','classes','up','down']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');s=z['sel'];b=np.load(A.parent/f'P376/{k}.npz');a=np.load(A.parent/f'P445/{k}.npz');v=np.load(A.parent/f'P448/{k}.npz');j=v['sel'];deep=(a['delta'][:,1,0]>1e-12)&(b['ranks'][j].min(1)>512)&(v['w'][j]>=0)
 assert np.array_equal(j[deep],s) and np.array_equal(v['h'][deep,0],z['top']) and np.array_equal(z['u'],np.load(A.parent/f'P291/source{k}.npz')['src'][s]) and np.array_equal(z['y'],b['y'][s])
 assert z['err']<1e-6 and all(str(z[t])==str(v[t]) for t in ('psha','qsha','gridsha'))
 print(k,'error',z['err'])
 for r,tag in enumerate(['wrong_photo','wrong_word']):
  B=z['auc'][r]*100;mask=np.isfinite(B[0]);assert np.isfinite(B[:,mask]).all() and (r or mask.sum()==[734,817][k]);y=z['y'][mask];B=B[:,mask];names=[f'{x}{i+1}' for i in range(12) for x in ['CLS','patch']]+['preLN','postLN','DD','CLIP','natural','incl','raw','soft','direct','cross']
  for f,d in [*zip(names,B),('patch11-CLS11',B[21]-B[20]),('DD-soft',B[26]-B[31]),('DD-raw',B[26]-B[30]),('raw-soft',B[30]-B[31]),('cross-direct',B[33]-B[32])]:
   row=[k+1,tag,len(y),f,*ci(d,y)];rows.append(row)
   if f in ['patch11-CLS11','DD-soft','DD-raw','cross-direct','cross','direct','raw-soft','DD','soft','patch11']:print(tag,len(y),f,np.round(row[4:7],2))
table(A/'results.csv',rows)
