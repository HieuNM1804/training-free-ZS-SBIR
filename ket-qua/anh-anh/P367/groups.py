from audit import A,read,ci,table,np
out=[['ext','role','group','n','classes','old','new','delta','contrib','lo','hi']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');y=z['y'];s=z['scores'][:,k].astype(float)*100;h=z['hit'];m,_,_=read(A.parent/f'P350/residual350a/{k}');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']]
 for j in [2,3,4]:
  d=s[:,j]-s[:,0];u=h[:,0];v=h[:,j];name=['p','m','both'][j-2];acc=0
  for nm,ix in [('new',~u&v),('lost',u&~v),('stayed',u&v),('miss',~u&~v&(r>0)),('absent',r<=0)]:
   val=ci(ix*d,y);out.append([k+1,name,nm,ix.sum(),len(np.unique(y[ix])),s[ix,0].mean(),s[ix,j].mean(),d[ix].mean(),*val[:3]]);acc+=ix.astype(int)
   if j==3:print(k+1,nm,int(ix.sum()),np.round(out[-1][5:],3))
  assert (acc==1).all()
table(A/'groups.csv',out)
