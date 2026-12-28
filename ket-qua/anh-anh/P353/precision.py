from audit import *
rows=[['split','P_before','P_after','avg_new','avg_gone','delta_correct','lowP_highAP','highAP','APup_Pdown','gain_if_Pdown','gain_if_not_Pdown','max_abs_ref']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');q=z['quad'];m,y,x=read(A.parent/f'P350/residual350a/{k}');b=x[:,1];v=x[np.arange(len(y)),1+z['chosen'][:,0]];d=v-b
 assert np.array_equal(z['y'],y) and np.max(abs(z['gap']))==0 and np.allclose(v[:,0],q[:,0,3]*100,atol=1e-5)
 up=d[:,0]>1;down=d[:,1]<0;hi=v[:,0]>95
 new=v[:,6]/100;gone=v[:,7]/100
 row=[k+1,b[:,1].mean(),v[:,1].mean(),new.mean(),gone.mean(),(new-gone).mean(),sum(hi&(v[:,1]<5)),sum(hi),sum(up&down),d[down,0].sum()/len(y),d[~down,0].sum()/len(y),z['gap'].max()];rows.append(row);print('precision',np.round(row,4))
table(A/'precision.csv',rows)
