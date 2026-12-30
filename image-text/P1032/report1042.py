from pathlib import Path
import numpy as np,csv,hashlib,sys,time,subprocess as sp
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def call(task,op):
 p=sp.run([sys.executable,'-Bu','transfer.py','abd630',task,op],capture_output=True,text=True);print((p.stdout+p.stderr)[-430:]);assert p.returncode==0 and 'Traceback' not in p.stdout and 'Error:' not in p.stdout
if 'run' in sys.argv:
 for task in ['p1041','p1042']:
  if task=='p1042':call(task,'launch')
  for j in range(50):
   r=sp.run([sys.executable,'-Bu','transfer.py','abd630',task,'fetch'],capture_output=True,text=True)
   if all(Path(f'{task}{i}.npz').is_file()for i in range(2)):break
   if 'Traceback' in r.stdout or 'Error:' in r.stdout:raise ValueError(r.stdout[-1200:])
   print(task,[(line[:65])for line in r.stdout.splitlines() if line.startswith(('gallery','done','verified','matched')) or (line[:1].isdigit() and ' ' in line and len(line)<50)][-4:]);time.sleep(35)
  else:raise RuntimeError(task)
  for i in range(2):
   b=np.load(f'{task}{i}.npz');assert str(b['code'])==sha(task+'.py')
   if task=='p1041':
    r=np.load(f'../P1028/p1028{i}.npz');j=b['idx'];e=abs(b['ap'][:,0]-r['out'][j,3]);print(i,len(j),e.max(),e.mean(),b['err'].max(),b['elapsed']);assert np.array_equal(b['y'],r['y'][j]) and e.max()<1e-5
rows=[]
for k,C in enumerate([25,21]):
 b=np.load(f'p1042{k}.npz');assert str(b['code'])==sha('p1042.py') and str(b['ref'])==sha(f'p1041{k}.npz');y=b['y'];I=np.random.default_rng(42).integers(C,size=(10000,C));print('Ext',k+1,'sec',float(b['elapsed']))
 for j,tag in enumerate(['all','wrong','right']):
  a=b['out'][:,j];m=a[:,0]>0;den=np.bincount(y[m],minlength=C)[I].sum(1);ok=den>0;X=a[m,1:]/a[m,:1];print(tag,m.sum(),int(a[:,0].sum()),'classes',len(np.unique(y[m])),'gaps',X[:,5:].mean(0))
  for name,x in zip(['raw','mean_removed','mean_control','shift_removed','shift_control','mean_vs_control','shift_vs_control'],[*X[:,:5].T,X[:,1]-X[:,2],X[:,3]-X[:,4]]):
   r=np.bincount(y[m],100*x,minlength=C)[I].sum(1);v=[100*x.mean(),*np.percentile(r[ok]/den[ok],[2.5,97.5])];rows.append([k+1,tag,name,m.sum(),a[:,0].sum(),*v,*X[:,5:].mean(0)])
   if j==0 or name=='raw':print(name,np.round(v,4))
with open('effects1042.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag method nq pairs win lo hi dlog dmean dfinal'.split());w.writerows(rows)
