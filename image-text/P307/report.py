from audit import *
rows=[['split','group','n','most_wrong','wrong_majority','correct_votes','no_true','stable','stable_majority_wrong','collision','null','delta','lo','hi']];detailed=[['split','class','n','dominant','votes','wrong_majority','no_true']]
for k in (0,1):
 t=np.load(A.parent/'P301'/f'{k}.npz');z=np.load(A.parent/'P302'/f'{k}.npz');r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];y=z['y'];assert np.array_equal(y,t['y']);h=t['h'];v=z['ap'].argmax(-1)[:,h];names=json.loads((A.parent/'P288/rank288a'/str(k)/'done.json').read_text())['names'];C=len(names)
 for tag,g in [('all',r!=0),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  a=v[:,g];yg=y[g];b=a[:,:,:,None]==np.arange(C);w=b.sum(2);stable=(b[0]&b[1]).sum(1);ns=stable.sum(1);ix=np.arange(len(yg));tr=w[:,ix,yg];w[:,ix,yg]=0;stable[ix,yg]=0
  f=w.max(2);obs=(w*(w-1)).sum(2).mean(0)/992;null=np.zeros_like(obs);no_true=(tr==0).mean(0)
  for j in np.unique(yg):
   use=yg==j;freq=b[:,use].mean(1);freq[:,:,j]=0
   null[use]=((freq.sum(1)**2).sum(1)-(freq**2).sum((1,2))).mean()/992
   if tag=='tail':
    wc=w[:,use].mean((0,1));detailed.append([k+1,names[j],use.sum(),names[wc.argmax()],wc.max(),(f[:,use]>16).mean(),no_true[use].mean()])
  row=[k+1,tag,len(yg),f.mean(),100*(f>16).mean(),tr.mean(),100*no_true.mean(),ns.mean(),100*(stable.max(1)>16).mean(),obs.mean()*100,null.mean()*100,*ci(100*(obs-null),yg)[:3]];rows.append(row);print(k+1,tag,np.round(row[2:],3))
table(A/'votes.csv',rows);table(A/'class_votes.csv',detailed)
