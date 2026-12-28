from audit import *
rows=[['split','m_min','m_med','m_max','mass','post','no_repeat','isolated_diff','interaction','lo','hi','wins','C','pos','neg']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');y=z['y'];x=z['scores'][:,k,:].astype(float)*100;h=z['hit'];m,pre,post=z['gain'].T;clean=m==1
 assert np.all(post<=pre+1e-5) and np.all(h[clean,:]==h[clean,0:1]);clean_err=abs(x[clean]-x[clean,5:6]).max(initial=0);assert clean_err<.001
 contrast=x[:,1]-x[:,2]-x[:,3]+x[:,5];row=[k+1,m.min(),np.median(m),m.max(),pre.mean(),post.mean(),sum(clean),clean_err,*ci(contrast,y)];rows.append(row);print(row)
 print('M vs no change',np.quantile(m,[.1,.5,.9]),'avg vs ctrl',np.mean(x[:,5]-x[:,0]),'median mass',np.median(pre),np.median(post))
table(A/'mechanism.csv',rows)
