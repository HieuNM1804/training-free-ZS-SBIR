from audit import *
rows=[['ext','top32','n','gain','loss','net','oracle_gate']]
for k in [0,1]:
 a=np.load(A/f'terms{k}.npz');u,v=a['scores'][:,k,:2].astype(float).T*100;d=v-u;h,b=a['hit'][:,:2].T
 for g,label in [(u>=0,'all'),(h&b,'kept'),(h&~b,'lost'),(~h&b,'new'),(~h&~b,'neither')]:
  rows.append([k+1,label,g.sum(),np.maximum(d*g,0).mean(),np.minimum(d*g,0).mean(),(d*g).mean(),u.mean()+np.maximum(d*g,0).mean()]);print(*rows[-1][:3],np.round(rows[-1][3:],4))
 assert np.isclose(sum(q[5] for q in rows[-4:]),d.mean())
table(A/'loss.csv',rows)
