from vocab import *
rows=[['split','excluded','scope','readout','n','empty','left','donor','receiver','difference','lo','hi']];audit=[]
for k in range(2):
 T,y,names,ent,ap,near=data(k);L=int(y.max()+1);ix=np.random.default_rng(42).integers(L,size=(10000,L));assert np.array_equal(ent,(names>=0)&(T[np.arange(len(T))^1]==names[:,None]).any(1)&~(T==names[:,None]).any(1));assert np.array_equal(near,read(436,f'{k}.npz')['near'])
 miss=read(376,f'{k}.npz')['ranks'][read(808,f'p813{k}.npz')['ids'].ravel(),2]>512
 for rule in ['exact','direct','component']:
  D=[];lens=[];cls=[];deep=[]
  for w in np.unique(names[ent]):
   mask=np.zeros(len(near),bool);mask[w]=True
   if rule!='exact':
    while True:
     old=mask.copy();mask[near[old]]=True;mask|=old[near]
     if rule=='direct' or np.array_equal(old,mask):break
    mask |= np.array([words[w] in v for v in words])
   audit.append([k+1,rule,words[w],int(mask.sum())])
   for i in np.flatnonzero(ent&(names==w)):
    a,b=T[i],T[i^1];p=[x[~mask[x]&~np.isin(x,t)] for x,t in [(b,a),(a,b)]];n=min(map(len,p));V=[]
    for x in p:
     h=ap[:,x[:n],y[i]];V.append([h[::-1][np.arange(2),h.argmax(1)].mean(),h[:,0].mean(),h.mean()] if n else [0]*3)
    D.append(V);lens.append(n);cls.append(y[i]);deep.append(miss[i])
  D=np.array(D);lens=np.array(lens);cls=np.array(cls);deep=np.array(deep)
  for tag,m in [('all',cls>=0),('deep',deep),('mid',~deep)]:
   for j,t in enumerate(['oracle','first','mean']):
    v,d=D[m,:,j].T;x=v-d;num=np.bincount(cls[m],x,minlength=L)[ix].sum(1);den=np.bincount(cls[m],minlength=L)[ix].sum(1);ci=np.percentile(num[den>0]/den[den>0],[2.5,97.5]);row=[k+1,rule,tag,t,len(x),int(sum(lens[m]==0)),lens[m].mean(),v.mean(),d.mean(),x.mean(),*ci];rows.append(row)
    if tag=='all' or rule=='component' and t=='mean':print(*row[:6],np.round(row[6:],3))
for p,X in [('robust841',rows),('exclusions841',[['split','excluded','name','n'],*audit])]:
 with open(p+'.csv','w',newline='')as f:csv.writer(f).writerows(X)
