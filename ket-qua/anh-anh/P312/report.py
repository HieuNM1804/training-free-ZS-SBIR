from audit import *
rows=[['split','set','n','valid','DD','S','adjusted','gain','lo','hi','won','C']]
for k in [0,1]:
 d=A.parent/'P310/null310a'/str(k);m,y,x=read(d);j=np.array(m['indices']);a=np.load(A.parent/f'P308/{k}effect512.npz');h=a['h'][j];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][j];v=np.load(A.parent/f'P302/{k}.npz')['ap'].argmax(-1)[:,h];bad=a['x'][:,0,j,1]
 ww=np.vstack([np.load(f)['ww'] for f in sorted(d.glob('part*.npz'))]);z=np.vstack([np.load(f)['tokens'] for f in sorted(d.glob('part*.npz'))]).reshape(len(y),6,32)[:,0];print('word overlap',(h==z).mean());v=np.load(A.parent/f'P302/{k}.npz')['ap'].argmax(-1)[:,z];g=(v==y[:,None]);b=(v==bad[:,:,None]);q=ww.reshape(1,len(y),3,4,8);a1=q[...,None]-q[...,None,:];pair=g.reshape(2,len(y),1,4,8,1)&b.reshape(2,len(y),1,4,1,8);nn=pair.sum((0,3,4,5));w=100*((.5+.5*np.sign(a1))*pair).sum((0,3,4,5))/nn.clip(1)
 for tag,mask in [('all',r!=0),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
  ok=mask&(nn[:,0]>0);row=[k+1,tag,mask.sum(),ok.sum(),*w[ok].mean(0)[[0,2,1]],*ci((w[:,2]-w[:,0])[ok],y[ok])[:5]];rows.append(row);print(k+1,tag,np.round(row[2:],3))
table(A/'competition.csv',rows)
