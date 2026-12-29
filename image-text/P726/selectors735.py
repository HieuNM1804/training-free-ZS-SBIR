from audit import *
rows=[['split','selector','metric','n','base','direct','delta','lo','hi','wins','nc']]
for k in range(2):
 z=np.load(f'p734{k}.npz');o=np.load(f'p733{k}.npz');orig=np.load(f'../P376/{k}.npz');idx=np.r_[z['idx'],z['extra']]; y=z['y'];v=z['scores'].astype(float);assert np.array_equal(y,orig['y'][idx]) and np.array_equal(y,o['y']);assert np.isfinite(v).all();v[:,:4]*=100;d=v[:,:,1]-v[:,:,0];p=orig['scores'][idx,:2];a=o['scores'][:,0];b=p[:,:,[0,1,3]].max((1,2))<.5;N=len(z['idx']);pilot=np.arange(len(y))<N
 # Exclude both contestants from the selection. These are controls, not independent random variables.
 for label,m in [('other3',b),('other3pilot',b&pilot),('other3repeat',b&~pilot),('clsimage',a[:,4]<.5),('message',a[:,5]<.5),('bothcontrols',(a[:,4]<.5)&(a[:,5]<.5)),('other3_and_message',b&(a[:,5]<.5))]:
  for h,key in enumerate(['APall','AP200','P200','AUC','first','cut_effect']):
   pair=v[m,h,:2] if h<5 else d[m,:2];r=[k+1,label,key,m.sum(),*pair.mean(0),*ci(pair[:,1]-pair[:,0],y[m])[:5]];rows.append(r)
   if h in [0,1,5]:print(k+1,label,key,m.sum(),np.round(r[6:9],3))
table(A/'selectors735.csv',rows)
