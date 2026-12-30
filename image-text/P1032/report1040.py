from pathlib import Path
import numpy as np,csv,hashlib,sys,time,subprocess as sp
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def call(task,op):
 p=sp.run([sys.executable,'-Bu','transfer.py','abd630',task,op],capture_output=True,text=True);print((p.stdout+p.stderr)[-430:]);assert p.returncode==0 and 'Traceback' not in p.stdout and 'Error:' not in p.stdout
if 'run' in sys.argv:
 for task,tool,indices in [('p1039b','single.py',[0]),('p1040','transfer.py',[0,1])]:
  if task=='p1040':call(task,'launch')
  for j in range(20):
   r=sp.run([sys.executable,'-Bu',tool,'abd630',task,'fetch'],capture_output=True,text=True);print((r.stdout+r.stderr)[-330:])
   if all(Path(f'{task}{i}.npz').is_file()for i in indices):break
   if 'Traceback' in r.stdout:raise ValueError(r.stdout[-800:])
   time.sleep(12)
  else:raise RuntimeError(task)
  for i in indices:
   b=np.load(f'{task}{i}.npz');assert str(b['code'])==sha(task+'.py') and np.max(b['err'])<1e-5
rows=[]
for k,C in enumerate([25,21]):
 b=np.load(f'p1040{k}.npz');assert str(b['code'])==sha('p1040.py') and str(b['ref'])==sha('p1039b0.npz' if k==0 else 'p10391.npz');y=b['y'];I=np.random.default_rng(42).integers(C,size=(10000,C));print('Ext',k+1,'sec',float(b['elapsed']),'err',b['err'])
 for j,tag in enumerate(['all','wrong','right']):
  a=b['out'][:,j];m=a[:,0]>0;den=np.bincount(y[m],minlength=C)[I].sum(1);ok=den>0;X=a[m,1:]/a[m,:1];print(tag,m.sum(),int(a[:,0].sum()),'classes',len(np.unique(y[m])),'gaps',X[:,5:].mean(0))
  for name,x in zip(['raw','mean_removed','mean_control','shift_removed','shift_control','mean_vs_control','shift_vs_control'],[*X[:,:5].T,X[:,1]-X[:,2],X[:,3]-X[:,4]]):
   r=np.bincount(y[m],100*x,minlength=C)[I].sum(1);v=[100*x.mean(),*np.percentile(r[ok]/den[ok],[2.5,97.5])];rows.append([k+1,tag,name,m.sum(),a[:,0].sum(),*v,*X[:,5:].mean(0)])
   if j==0 or name=='raw':print(name,np.round(v,4))
with open('effects1040.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag method nq pairs win lo hi dlog dmean dfinal'.split());w.writerows(rows)
