from pull import *
from report import Bootstrap
P=D.parent/'P115/segments';M=read(D/'segments/0/00100.json');out={};V=[];Q=[];L=[];Y=[];C=[];W=[];U=[];H=[];T=[]
for g in (0,1):
 for f in sorted((P/str(g)).glob('*.json')):
  p=f.with_suffix('.npz');assert sha(p.read_bytes())==read(f)['sha'];v=np.load(p);q=D/'segments'/str(g)/f.name
  if q.stem<'07001':
   b=q.with_suffix('.npz').read_bytes();validate(g,int(q.stem),read(q),b);a=np.load(io.BytesIO(b));np.testing.assert_array_equal(v['sketches'],a['sketches']);np.testing.assert_array_equal(a['ap_all'][:,:5],v['ap_all'][:,[0,1,2,6,8]]);V.append(a['ap200']);Q.append(a['pair_changes']);L.append(a['ap_all'][:,6]);C.append(a['pair_changes'][:,M['pairs'].index([6,4])]);W.append(a['ap_all']);H.append(a['path_data']);T.append(a['class_ids'])
  else:L.append(np.ones(len(v['sketches'])))
  U.append(v['ap_all'][:,[0,1,8]]);Y.append(v['class_ids'])
u,y,l,c,w,h,t=map(np.concatenate,(U,Y,L,C,W,H,T));assert (len(l),len(w))==(14179,14000);bs=Bootstrap(y);sub=Bootstrap(t);out['n']=len(w);out['upper']=100*l.mean();out['anchors']=100*u.mean(0,dtype=float);out['upper_delta']=[bs.ci(bs.total(100*(l-v))) for v in u.T];out['observed']=100*w.mean(0,dtype=float);out['transitions']=c.sum(0);out['mass']=100*h[:,:4,1,0].mean(0);out['E']=sub.ci(sub.total(100*(h[:,0,6,1]-h[:,0,13,1])),sub.total(h[:,0,6,0]));out['d']=sub.ci(sub.total(100*(w[:,6].astype(float)-w[:,4])))
# Worst-case bounds from the known FP ledger of the missing rows, never impute AP.
missing=[]
for g in (0,1):
 f=P/str(g)/('07090.npz' if not g else '07089.npz');missing.extend(1.-np.load(f)['ap_all'][:,1].astype(float))
assert len(missing)==179
A=h[:,0,6,0].sum();B=h[:,1,6,0].sum();N=(h[:,0,6,1]-h[:,0,13,1]).sum();R=sum(missing)+len(missing)*2e-6
assert A>abs(N) and B>0
out.update(missing_n=len(missing),missing_FP_loss_max=100*R/14179,E_bounds=100*np.array([A,A+R])/14179,Cother_bounds=100*np.array([B,B+R])/14179,paired_E_bounds=100*(N+np.array([-R,R]))/(A+R),ratio_bounds=np.array([B/(A+R),(B+R)/A]),source_omitted=True)
out['scope']='Only 14000 matched sketches, no missing-row imputation in estimates'
out['names']=M['modes'];out['map200']=100*np.concatenate(V).mean(axis=0,dtype=float);out['transition_fields']=M['pair_fields'];out['vs_mode']={};q=np.concatenate(Q)
for j,n in enumerate(M['modes']):
 if j==6: continue
 out['vs_mode'][n]=dict(delta=sub.ci(sub.total(100*(w[:,6].astype(float)-w[:,j]))),counts=q[:,M['pairs'].index([6,j])].sum(0))
out['E_success']=100*h[:,0,[6,13],1].sum(0)/A
out['modes_receipts']=[sha(p.read_bytes()) for p in sorted((D/'segments').rglob('*.npz')) if int(p.stem)<=7000]
assert len(out['modes_receipts'])==140
print({k:y for k,y in out.items() if 'bounds' in k or k.startswith('missing')});(D/'partial14000.json').write_text(json.dumps(out,default=lambda x:x.tolist(),indent=2))
