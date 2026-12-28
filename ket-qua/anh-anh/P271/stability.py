from audit import *
rows=[['split','criterion','n','top1_changed','mAP','delta','lo','hi','classes_gain','classes','up','down']]
for k in [0,1]:
 p=A/'referent271a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);a=np.concatenate([np.load(p/f)['tokens'] for f,_ in json.loads((p/'checksums.json').read_text())]);scores=x[:,1:,0];r=np.arange(len(y));aa=a[:,:,0];eq=(aa[:,:,None]==aa[:,None,:]);agree=eq.sum(2);top10=(aa[:,:,None,None]==a[:,None,:,:]).any(3).sum(2)
 for name,ix in [('repeat_top1',agree.argmax(1)),('repeat_in_10',top10.argmax(1)),('bound11_10',scores[:,:2].argmax(1)),('bound11_9',scores[:,:3].argmax(1)),('bound11_6',scores.argmax(1))]:
  u=scores[r,ix];v=scores[:,0];row=[k+1,name,(ix!=0).sum(),(aa[r,ix]!=aa[:,0]).sum(),u.mean(),*ci(u-v,y)];rows.append(row);print(k+1,name,np.round(row[2:9],2))
table(A/'stability.csv',rows)
