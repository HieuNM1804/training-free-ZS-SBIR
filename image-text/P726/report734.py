from audit import *
rows=[['split','group','n','method','metric','p376','alt','change','lo','hi','wins','nc','gross_pos','gross_neg']]; checks=[]
for k in (0,1):
 z=np.load(f'p734{k}.npz');o=np.load(f'p733{k}.npz');p=np.load(f'../P376/{k}.npz');ids=np.r_[z['idx'],z['extra']];v=z['scores'].astype('f8');y=z['y'];assert all(np.array_equal(z[key],o[key])for key in ['idx','extra','model','psha','gallery','qsha','y']);assert z['checks'].max()<.00002 and np.isfinite(v).all()
 e=abs(v[:,k]-o['scores'][:,0,:][:,[1,2,5]]);assert e.mean()<1e-5;print('replay',k,e.mean(),e.max());checks.append([k+1,e.mean(),e.max(),z['checks'].max()]);v[:,:4]*=100
 a=p['scores'][ids,:2].max(2)<.5;g=a[:,k];pilot=np.arange(len(y))<len(z['idx']);
 for label,m in [('all',y>=0),('fixed',g),('pilot',g&pilot),('repeat',g&~pilot),('byall',a[:,0]),('by200',a[:,1]),('both',a.all(1))]:
  for j in [1,2]:
   d=v[m,:,j]-v[m,:,0];v2=np.stack([d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,1]-d[:,0]],1)
   for h,key in enumerate(['APall','AP200','P200','AUC','first','cut_effect']):
    b,c=[v[m,h,l].mean()for l in [0,j]] if h<5 else [d[:,0].mean(),d[:,1].mean()];row=[k+1,label,int(m.sum()),z['names'][j],key,b,c,*ci(v2[:,h],y[m])];rows.append(row)
    if label in ['fixed','both','byall','by200'] and j==1 and (label=='fixed' or h in (0,1)):print(k+1,label,m.sum(),key,np.round(row[5:10],3))
table(A/'matched734.csv',rows);table(A/'replay734.csv',[['split','mean','max','max_metric_error'],*checks])
