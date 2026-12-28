from audit import *
rows=[['split','selection','n','usable','auc_dd','auc_patch','delta','lo','hi','acc_dd','acc_patch']]
for k in range(2):
 m,y,x=read(A.parent/'P288/rank288a'/str(k));z=np.load(A/f'{k}.npz');s=z['s'];ids=z['ids'];r=np.load(A.parent/'P290'/str(k)/'depth.npz')['r'];src=np.load(A.parent/'P291'/f'source{k}.npz')['src'];train=np.random.default_rng(42).random(max(src)+1)[src]<.5
 names=list(csv.DictReader((A/'by_source.csv').open()));pairs=[(m['names'].index(w['class']),m['names'].index(w['rival'])) for w in names if w['split']==str(k+1)]
 for tag,H in [('all',r[:,0]>0),('dd',r[:,0]>512),('patch10a',r[:,16]>512),('either',r[:,[0,16]].max(1)>512),('both',r[:,[0,16]].min(1)>512),('native',r[:,1]>512)]:
  test=~train&H;data=[]
  for a,b in pairs:
   i,j=[list(ids).index(c) for c in (a,b)];d=s[:,[0,16],i]-s[:,[0,16],j];u=d[test&(y==a)];v=d[test&(y==b)]
   if min(len(u),len(v))<2:continue
   data.append(np.r_[np.mean(u[:,None]>v,(0,1)),((u>0).mean(0)+(v<0).mean(0))*.5])
  data=np.array(data)*100;av=data.mean(0);row=[k+1,tag,sum(test),len(data),*av[:2],*ci(data[:,1]-data[:,0],np.arange(len(data)))[:3],*av[2:]];print(tag,np.round(row[2:],2));rows.append(row)
table(A/'selection.csv',rows)
