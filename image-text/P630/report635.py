from audit import *
rows=[['ext','precision','method','AP','abs_ap_vs_reconstruction','max_ap_delta','ties_at_200','rank_mismatch','max_changed_positions']]
for k in [0,1]:
 z=np.load(A/f'd635{k}.npz');old=np.load(A/f'd634{k}.npz');v=z['v'];assert np.array_equal(z['idx'],old['idx']) and np.array_equal(z['y'],old['y']);d=100*abs(v[:,0,:3]-old['scores'][:,0,1:]);print('match',d.mean(0),d.max(0));assert d.max()<1e-4
 for j in range(9):
  a=v[:,0,j]*100;e=abs(a-v[:,0,j//3*3+1]*100);t=v[:,1,j];f=v[:,2,j];row=[k+1,['kd32','kd64','raw64'][j//3],['aligned','formula','scaled'][j%3],a.mean(),e.mean(),e.max(),sum(t>1),sum(f>0),f.max()];rows.append(row); print(*row[:3],np.round(row[3:],7))
table(A/'results635.csv',rows)
