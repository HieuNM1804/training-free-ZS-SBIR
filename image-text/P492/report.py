from audit import *
rows=[['ext','class','base','patch','delta','APall_delta','AP200_delta','new','lost','base_blank','patch_blank','wrong_class','wrong_in200','first_wrong_class','flips','undo_patch_word','undo_DD_word','undo_worst','worst_word','worst_n','contribution']];gates=[['ext','stratum','n','base','patch','oracle','impact','lo','hi']]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');ref=np.load(A.parent/f'P491/terms{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');assert all(np.array_equal(a[z],ref[z]) for z in ('scores','hit','idx','y','qsha','psha'));assert np.array_equal(y,a['y'])
 s=a['scores'].astype(float)*100;d=s[:,:,1]-s[:,:,0];h=a['hit'];v=a['dist'];w=a['words'];g=a['gap'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];n=len(y);assert np.array_equal(s[:,k,0],x[:,1,0]) and (v.sum(2)==200).all();names=m['names']
 for j,name in enumerate(names):
  b=y==j;z=v[b,1].sum(0);z[j]=0;alt=z.argmax();f=b&(g[:,0]>0)&(g[:,1]<0);t=np.bincount(w[b,5]);row=[k+1,name,*s[b,k,:2].mean(0),d[b,k].mean(),*d[b,:2].mean(0),(~h[b,0]&h[b,1]).sum(),(h[b,0]&~h[b,1]).sum(),*(s[b,1,:2]==0).sum(0),names[alt],z[alt],(w[b,1]==alt).sum(),f.sum(),*[(g[f,1]-g[f,u]>0).sum() for u in (4,3,2)],t.argmax(),t.max(),(b*d[:,k]).mean()];rows.append(row)
  if abs(row[4])>9:print(row[:2],np.round(row[2:7],2),row[11],list(map(int,row[12:20])),round(row[-1],3))
 for tag,b in [('all',r>=-1),('absent',r<1),('33-512',(r>32)&(r<=512)),('deep',r>512),('new',~h[:,0]&h[:,1]),('lost',h[:,0]&~h[:,1]),('both',h[:,0]&h[:,1]),('neither',~h[:,0]&~h[:,1])]:
  row=[k+1,tag,b.sum(),*s[b,k,:2].mean(0),s[b,k,:2].max(1).mean(),*ci(b*d[:,k],y)[:3]];gates.append(row);print(tag,np.round(row[2:],3))
table(A/'classes.csv',rows);table(A/'gates.csv',gates)
