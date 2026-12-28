from pair import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','rival','group','test','n','pairs','mean','lo','hi','wins','classes','up','down']];checks=[]
for k in (0,1):
 def read(n,f):return np.load(A.parent/f'P{n}/{f}{k}.npz')
 z=read(462,'rival');L=read(460,'logs');a=read(376,'');u=read(291,'source');x=z['x'];y=z['y'];w=z['g'][x[:,:2].astype(int)].T
 assert all(np.array_equal(y,f['y'])for f in [L,a,u]) and (w!=y).all() and z['qsha']==L['qsha'] and z['psha']==a['psha'] and z['gallery']==a['gallery']
 Q=L['p'].astype(float);C=Q.shape[1];names=np.array([np.unique(L['w'][y==c]).item()for c in range(C)])>=0;hit=x[:,2]>0;D=a['scores'][:,k,0].astype(float)
 checks.append([k+1,len(y),hit.sum().item(),D.mean()*100,x[:,3].astype(float).mean()*100,abs(x[:,3]-D).mean()*100,100*(w[0]!=w[1]).mean()]);print('split',checks[-1])
 vals=[evaluate(Q,y,W,names,u['src'],hit)for W in w];inter=(vals[0][1][:,0]>0)&(vals[1][1][:,0]>0)
 for method,(o,count) in zip(('DD','masked'),vals):
  for group,t,sel in [('all',0,y>=0),('top1',0,hit),('both',1,hit),('common',0,inter),('miss',0,~hit)]:
   valid=(count[:,t]>0)&sel;X=o[valid,t].T;assert np.isfinite(X).all()
   for label,d in zip(('two','actual','uniform','freq','one_real','one_uniform','c_beats','one_two','delta','freq_delta','single_delta'),[*X,X[2]-X[1],X[3]-X[1],X[5]-X[4]]):
    row=[k+1,method,group,label,len(d),count[valid,t].sum(),*ci(d,y[valid])];rows.append(row)
    if label=='delta':print(*row[:6],np.round([X[0].mean(),X[1].mean(),X[2].mean(),*row[6:9]],3))
table(A/'scores.csv',rows);table(A/'checks.csv',[['ext','n','hits','DD','replica','mae','change']]+checks)
