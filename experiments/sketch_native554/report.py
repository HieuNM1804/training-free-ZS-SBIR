from audit import *
rows=[['ext','role','AP','delta','lo','hi','win','classes','gain','loss','new','lost','deep','top1mass','P200']];checks=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];assert np.array_equal(y,a['y']) and all(np.array_equal(a[t],m[t])for t in ['psha','qsha']);v=a['scores'][:,k].astype(float)*100; h=a['hit'];assert np.array_equal(v[:,0],x[:,1,0]); checks.append(float(a['checks']))
 for j,name in enumerate(['DD','native','ddRisk','inclusive','natural']):
  row=[k+1,name,v[:,j].mean(),*ci(v[:,j]-v[:,0],y),(~h[:,0]&h[:,j]).sum(),(h[:,0]&~h[:,j]).sum(),((r>512)&h[:,j]).sum(),a['ratios'][:,j].mean(),a['scores'][:,2,j].mean()*100];rows.append(row);print(k+1,name,np.round(row[2:6],4),np.round(row[11:15],4))
 for j in (2,3,4):
  delta=ci(v[:,1]-v[:,j],y)[:3];print('vs',j,np.round(delta,4),'same choice',np.mean(a['choice'][:,0]==a['choice'][:,j-1]));checks.append(delta)
table(A/'scores.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))
