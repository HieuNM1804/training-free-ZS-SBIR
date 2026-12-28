from audit import *
rows=[['ext','measure','sources','n_sketch','mean','lo','hi','classes_win','classes','up','down']]
for k in [0,1]:
 z=np.load(A/f'{k}.npz');o=np.load(A.parent/f'P453/{k}.npz');s=json.loads((A/f'encoded{k}.json').read_text())['indices'];src=np.load(A.parent/f'P291/source{k}.npz');u=src['src'][s];y=z['y'];assert np.array_equal(src['y'][s],y) and np.array_equal(o['y'],y)
 assert s==json.loads((A.parent/f'P453/encoded{k}.json').read_text())['indices']
 X=np.column_stack([z['scores'][:,k,:4],o['scores'][:,k,1:4]]).astype(float)*100
 H=X-X[:,0,None];W=(H==H.max(1,keepdims=True));W=W/W.sum(1,keepdims=True)
 out=[];nq=0
 for sid in np.unique(u):
  ii=np.where(u==sid)[0];n=len(ii)
  if n<2:continue
  c=y[ii[0]];assert (y[ii]==c).all();jj=np.where((y==c)&(u!=sid))[0];assert len(jj)>0;nq+=n
  gain=H[ii];oracle=gain.max(1).mean();one=gain.mean(0).max();donor=(W[ii].sum(0)-W[ii])/(n-1);ctrl=W[jj].mean(0)
  t=(gain*donor).sum()/n;r=(gain*ctrl).sum()/n
  match=(W[ii]*donor).sum()/n;sham=(W[ii]*ctrl).sum()/n
  out.append([c,X[ii,0].mean(),oracle,one,t,r,t-r,100*match,100*sham,100*(match-sham)])
 Y,*vals=np.array(out).T
 for nm,value in zip(('DD','oracle_gain','shared_gain','transfer_gain','class_gain','transfer_vs_other','match','class_match','match_delta'),vals):
  row=[k+1,nm,len(Y),nq,*ci(value,Y)];print(row[:4],np.round(row[4:7],4));rows.append(row)
table(A/'transfer.csv',rows)
