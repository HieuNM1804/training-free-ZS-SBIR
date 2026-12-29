from audit import *
rows=[['split','q','p','n','miss','rescue','new_miss','AP','diff','lo','hi','wins','gross_up','gross_down','P200','rescue_part','hit_part','entered','exited','rescued_AP50','median_miss_rank']]
for k in range(2):
 z=np.load(A/f'd649{k}.npz');o=np.load(A.parent/'P630'/f'd630{k}.npz');x=z['v'];y=z['y'];assert np.array_equal(y,o['y']) and np.array_equal(z['idx'],o['idx']);assert np.isfinite(x).all() and max(z['checks'])<2e-5
 err=abs(x[:,:2,0]-o['scores'][:,:2,0]).max();print('AP max err',err,'peak',z['peak']);assert err<2.e-5
 miss=x[:,0,1]==0
 assert np.array_equal(x[:,:,1]-x[:,0:1,1],x[:,:,3]-x[:,:,4]); assert np.array_equal(x[:,0,1],np.rint(200*o['scores'][:,0,1]))
 for j,(q,p) in enumerate(z['pairs']):
  ap,h,r,en,ex,first=x[:,j].T;d=100*(ap-x[:,0,0]);m,lo,hi,w,c,up,down=ci(d,y);a=100*(ap*miss).mean();b=(d*(~miss)).mean();assert abs(m-a-b)<1e-5 or k==0
  row=[k+1,q,p,len(y),int(miss.sum()),int((miss&(h>0)).sum()),int((~miss&(h==0)).sum()),100*ap.mean(),m,lo,hi,w,up,down,h.mean()/2,(d*miss).mean(),b,en.mean(),ex.mean(),int((miss&(ap>=.5)).sum()),np.median(r[miss]) if miss.any() else None];rows.append(row);print(*row[:7],np.round(row[7:20],3),row[20]);
table(A/'results649.csv',rows)
