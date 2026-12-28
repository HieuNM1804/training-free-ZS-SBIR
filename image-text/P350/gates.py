from audit import *
rows=[['split','rule','mAP','delta','L','H','wins','C','up','down','new','lost','tail','deep','deep_gain','hit_benefit','miss_benefit','mode','mode_fraction']]
for k in [0,1]:
 p=A/sys.argv[1]/str(k);m,y,x=read(p);i=np.arange(len(y));sel=m['indices'];ap=x[:,1:,0];dd=ap[:,0];d=ap-dd[:,None]
 t,g=[np.concatenate([np.load(p/f)[field] for f,h in json.loads((p/'checksums.json').read_text())]) for field in ['tokens','geometry']];assert g.shape==(len(i),22,2) and np.isfinite(g).all()
 a=np.load(A.parent/f'P295/eval{k}.npz');assert np.array_equal(a['q'][sel],y);w=a['w'][y];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][sel];deep=r>512
 h=(t==w[:,None,None]).any(2);base=h[:,0];assert np.array_equal(base,(r>0)&(r<=32))
 def add(role,a):
  gain=d[i,a];new=h[i,a]&~base;lost=base&~h[i,a];bc=np.bincount(a)
  rec=[k+1,role,ap[i,a].mean(),*ci(gain,y),new.sum(),lost.sum(),deep.sum(),sum(new&deep),gain[deep&new].sum()/len(y),gain[new].sum()/len(y),gain[~new].sum()/len(y),bc.argmax(),bc.max()/len(y)];rows.append(rec);print(k+1,role,np.round(rec[2:6],3),rec[10:14],np.round(rec[14:17],3))
 add('largest_CKA_change',g[:,:,0].argmax(1)+1);add('smallest_CKA_change',g[:,:,0].argmin(1)+1);add('largest_relative_change',g[:,:,1].argmax(1)+1)
 add('oracle_AP',ap.argmax(1));add('oracle_hit_or_DD',np.where(h&~base[:,None],ap,-1).argmax(1));add('oracle_both',np.where(h&~base[:,None],d,0).argmax(1));add('oracle_no_hit_change',np.where(h==base[:,None],ap,-1).argmax(1))
table(A/'gates.csv',rows)
