from audit import *
rows=[['split','group','term','n','within','lo','hi','contrib','clo','chi']]
for k in (0,1):
 p=A.parent/f'P350/residual350a/{k}';m,y,x=read(p);i=m['indices'];z=np.load(A.parent/f'P376/{k}.npz');cv=np.load(A.parent/f'P370/{k}.npz');assert np.array_equal(cv['y'],y) and np.array_equal(y,z['y'][i]);r=z['ranks'][i];w=z['w'][i];assert np.array_equal(w,cv['w'])
 tok=np.concatenate([np.load(p/f)['tokens'] for f,h in json.loads((p/'checksums.json').read_text())]);hit=(tok==w[:,None,None]).any((1,2));v=cv['values'].astype(float)*100;u=v.argmax(3);test=np.take_along_axis(v[:,:,::-1],u[:,:,:,None],axis=3)[...,0];d=(test-v[:,:,::-1,0]).mean(2);deep=(r>512).all(1)
 for name,mask in [('all4',deep),('nohit',deep&~hit),('out32',(r>32).all(1)),('out32_nohit',(r>32).all(1)&~hit)]:
  for j,nm in enumerate(['real','vs_mirror','vs_random','vs_preserve']):
   g=d[:,0] if j==0 else d[:,0]-d[:,j];a=ci(g[mask],y[mask]);b=ci(g*mask,y);rows.append([k+1,name,nm,mask.sum(),*a[:3],*b[:3]])
   if name in ['all4','nohit']:print(k+1,name,nm,mask.sum(),np.round(a[:3],3),round(b[0],3))
table(A/'terms.csv',rows)
