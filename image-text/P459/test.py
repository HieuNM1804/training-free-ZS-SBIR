from audit import *
assert sha(A/'plan.md')=='a2cf925c7cfe51a2443268ef2d618123aa893a2f12d1450b92a2eff9e7ac0b0a'
rows=[['ext','set','test','n','value','lo','hi','wins','classes','up','down']]
for k in (0,1):
 a=np.load(A.parent/f'P449/{k}.npz');b=np.load(A.parent/f'P458/rank{k}.npz');s=a['sel'];y=a['y'];Y=b['y'];u=np.load(A.parent/f'P291/source{k}.npz')['src'];w=a['wrong'];R=np.log(b['res'][:,:,0].astype(float));J=np.array(json.loads((A.parent/f'P350/residual350a/{k}/done.json').read_text())['indices'])
 assert np.array_equal(y,Y[s]) and np.array_equal(a['w'],b['w'][s]) and np.array_equal(u[s],a['u'])
 H=np.zeros((3,R.shape[1],R.shape[1]))
 for i in np.unique(y):
  for j in np.unique(y):
   if i>=j:continue
   mask=(Y!=i)&(Y!=j);d=R[:,j]-R[:,i]
   H[:,i,j]=[np.median(d[mask&t]) for t in [True,u%2==0,u%2==1]];H[:,j,i]=-H[:,i,j]
 for tag,use in [('all',s>=0),('noPilot',~np.isin(s,J))]:
  same=(w[:,None]==w)&use[:,None]&use
  pos=same&(y[:,None]==y)&(a['u'][:,None]!=a['u']);neg=same&(y[:,None]!=y)
  ok=pos.any(1)&neg.any(1)
  if tag=='all':assert np.array_equal(ok,np.isfinite(a['auc'][0,32]))
  M=R[s][:,y]-R[s,y,None];h=H[:,y[:,None],y];t=neg[ok]/neg[ok].sum(1,keepdims=True)
  def win(d):return ((np.sign(d[ok])+1)*50*t).sum(1)
  x=win(M);z=win(M+M.T);m=win(M-h[0]);v=win(M-h[1]);l=win(M-h[2]);q=win(M+h[0]);bal=(x+win(M.T))/2
  # Verify with integer rank comparisons independent of log ratios.
  K=b['res'][s,:,0].astype('int64');B=K[:,y];D=K[np.arange(len(s)),y];cross=B*B.T-D[:,None]*D[None,:]
  err=np.abs(z-win(cross));print('cross-check max error',err.max());assert err.max()<1e-8
  if tag=='all':assert np.allclose(x,a['auc'][0,32,ok]*100,atol=1e-5)
  assert np.allclose(x,win(B-D[:,None]),atol=1e-8)
  out=dict(direct=x,paired=z,median=m,even=v,odd=l,reverse=q,balanced=bal,paired_gain=z-x,median_gain=m-x,even_gain=v-x,odd_gain=l-x,half=m-(x+z)/2)
  if tag=='all':out['raw_diff']=x-a['auc'][0,32,ok]*100
  for f,d in out.items():
   row=[k+1,tag,f,len(x),*ci(d,y[ok])];rows.append(row)
   if tag=='all' or f=='median_gain':print(*row[:4],np.round(row[4:7],3))
table(A/'scores.csv',rows)
