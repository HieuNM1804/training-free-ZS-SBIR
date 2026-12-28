from audit import *
rows=[['split','group','score','n','delta','lo','hi','won','classes','min_weight']]
for k in (0,1):
 d=A/'null310a'/str(k);m,y,x=read(d);j=np.array(m['indices']);files=sorted(d.glob('part*.npz'));h=np.vstack([np.load(f)['tokens'] for f in files]).reshape(len(y),6,32)[:,0];ww=np.vstack([np.load(f)['ww'] for f in files]);ap=np.load(A.parent/'P302'/f'{k}.npz')['ap'];r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'][j];v=ap.argmax(-1)[:,h];correct=(v==y[:,None]).reshape(2,len(y),1,4,8);L=np.log(ww.astype(float).clip(1.e-40)).reshape(1,len(y),3,4,8);n=correct.sum(-1);valid=(n>0)&(n<8);delta=(L*correct).sum(-1)/n.clip(1)-(L*~correct).sum(-1)/(8-n).clip(1);delta=(delta*valid).sum((0,3))/valid.sum((0,3)).clip(1)
 for tag,g in [('all',r!=0),('tail',r>512),('in',(r>0)&(r<=32))]:
  ok=valid.any((0,2,3))&g
  for i,role in enumerate(['DD','excess','raw']):
   a=[k+1,tag,role,ok.sum(),*ci(delta[ok,i],y[ok])[:5],ww[:,i].min()];rows.append(a);print(k,tag,role,np.round(a[3:],4))
table(A/'matched.csv',rows)
