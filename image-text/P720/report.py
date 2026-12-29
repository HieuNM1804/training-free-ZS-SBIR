from audit import *
r=[['split','arm','pilot','check','delta','lo','hi','wins','classes','hits_diff','target','others']];a=[['split','term','n','arm','AP0','AP_old601','AP_old1','AP_own1','AP_global1','AP_own','AP_global','Q0','Qold1','Qown1','P0','Pold1','Pown1','other_delta1']]
F=json.loads(Path('freeze.json').read_text());W=list(F['prompts']);ids=np.load('ids.npz')['index'];w=json.loads(Path('../P717/names.json').read_text());assert [w[i]for i in ids]==W
for k in range(2):
 z=np.load(f'p721{k}.npz');f=np.load(f'fresh{k}.npz');o=np.load(f'../P717/p717{k}.npz');y=z['y'];C=f['classes'].tolist();names=z['names'].tolist();ap=z['ap'].astype('f8')*100;x=z['pilot']*100;h=z['hits'].astype(float);print(k,z['checks'],ap.shape)
 assert str(z['freeze'])==sha(Path('freeze.json')) and str(z['bank'])==sha(Path('ids.npz')) and str(z['model'])==str(f['model']) and str(z['qhash'])==str(f['h']) and np.array_equal(z['idx'],f['idx']) and np.array_equal(y,f['y'])
 assert np.max(np.abs(x[:,:2].mean(0)-o['scores'][:,0,3:5].mean(0)*100))<.02
 T=np.array([C[j].replace('_',' ')in W for j in y]);print(T.sum(),len(y))
 for j in range(9):
  d=ap[:,j]-ap[:,0];u=[k+1,names[j],x[:,j].mean(),ap[:,j].mean(),*ci(d,y)[:5],(h[:,j]-h[:,0]).mean(),d[T].mean(),d[~T].mean()];r.append(u);print(names[j],np.round(u[2:],3))
 for l,v in enumerate(W):
  if v.replace(' ','_')not in C:continue
  c=C.index(v.replace(' ','_'));m=y==c;u,g,b=[names.index(key+str(l))for key in ('own','global','old')];I=[0,b,u];p=z['p'][c,I];q=z['q'][m][:,I];arm=F['arms'][F['selection'][l][0]];row=[k+1,v,m.sum(),arm,*ap[m][:,[0,1,b,u,g,2,3]].mean(0),*((q==ids[l]).mean(0)*100),*(p[:,ids[l]]/p.sum(1)*100),(ap[~m,u]-ap[~m,0]).mean()];a.append(row);print(v,arm,np.round([*row[4:8],*row[11:]],2))
table(A/'result.csv',r);table(A/'classes.csv',a)
