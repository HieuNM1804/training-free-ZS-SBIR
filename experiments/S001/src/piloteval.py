from pairmetrics import *
@t.inference_mode()
def run(split):
 m,l,p,src=metadata();h=np.load('pilot-meta.npz');ix=h['indices'];u=l[ix];o=src[ix];s=t.tensor(np.load('pilot.npy'),device='cuda');b=s[:,0];hn,hp=pairs(b,u,p,o);store={}
 # Match each non-source relevant photo to a wrong one within .002 cosine.
 groups=[]
 for row,y,orig in zip(b,u,o):
    pos=t.where(p==y)[0];pos=pos[pos!=orig];neg=t.where(p!=y)[0];a,j=row[neg].sort();idx=t.searchsorted(a,row[pos]);il=(idx-1).clamp_min(0);ir=idx.clamp_max(len(a)-1)
    cand=neg[j[t.where((a[il]-row[pos]).abs()<(a[ir]-row[pos]).abs(),il,ir)]];good=(row[pos]-row[cand]).abs()<=.002;groups.append((pos[good],cand[good]))
 for i,name in enumerate(h['keys']):
    v=s[:,i];a=assess(split,v,u,p,o,hn,hp);indices,exact=ref_eval(v,u,p,split,True);assert np.abs(exact-a[:,:2]).max()<.0002
    rows=[]
    for j,(pos,neg) in enumerate(groups):
      z=b[j,pos]-b[j,neg];r=v[j,pos]-v[j,neg];rows.append(t.stack([(r-z).mean(),((z<=0)&(r>0)).float().mean(),((z>0)&(r<=0)).float().mean(),(r>0).float().mean()]))
    store[str(name)]=np.column_stack((a,t.stack(rows).cpu().numpy()));log(str(name),a[:,:2].mean(0),np.nanmean(store[str(name)][:,-4:],axis=0))
 np.savez('pilot-report.npz',**store,count=[len(x) for x,y in groups]);log('done')
if __name__=='__main__':run(sys.argv[1])
