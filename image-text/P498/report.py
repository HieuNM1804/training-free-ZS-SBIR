from audit import *
rows=[['ext','role','delta','lo','hi','win','classes','gain','loss']];ck=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');y=a['y'];s=a['scores'];v=s[:,k].astype(float)*100;t=a['meas'];c=[]
 for idx,n,col in [(0,495,0),(1,495,17),(3,497,4)]:
  b=np.load(A.parent/f'P{n}/terms{k}.npz');assert all(np.array_equal(a[j],b[j]) for j in ['y','idx','qsha','psha']);diff=abs(s[:,:,idx]-b['scores'][:,:,col]);c.append([float(diff.mean()),float(diff.max()),int((a['hit'][:,idx]!=b['hit'][:,col]).sum())]);print(idx,c[-1]);assert c[-1][2]==0 and diff.mean()<1e-5
 print('std ratio quantiles',np.percentile(t[:,0],[5,50,95]),'err',t[:,1].max());ck.append([c,np.percentile(t[:,0],[5,50,95]).tolist(),float(t[:,1].max())]);assert t[:,1].max()<1e-4
 for tag,d in [('write',v[:,1]-v[:,0]),('offset',v[:,2]-v[:,0]),('offset-no-mlp',v[:,3]-v[:,1]),('interaction',v[:,3]-v[:,1]-v[:,2]+v[:,0]),('actual',v[:,3]-v[:,0])]:
  r=[k+1,tag,*ci(d,y)];print(tag,np.round(r[2:5],4));rows.append(r)
table(A/'scores.csv',rows);(A/'checks.json').write_text(json.dumps(ck,indent=2))
