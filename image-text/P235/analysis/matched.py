from literal import *
ix=np.load(R/'match.npy').astype(int);assert len(ix)==14179 and (z['py'][ix]==y).all()
assert np.unique(ix).size==np.unique(np.column_stack([ix,u]),axis=0).shape[0]==2500
g=good[y];F=H['q'][:,1,0,0];Q=H['q'][:,1,0,2];P=H['p'][ix,1,1,2]
def matched(f):
    M={};L={}
    for a,b in [(0,1),(0,0),(1,1)]:
        t=100.*(H['p'][ix,1,b,2].astype(float)-H['q'][:,1,a,2]);M[str(a)+str(b)]=ci(t,y,good)
    for tag,h in [('sketch_only',~Q&P),('photo_only',Q&~P),('both_miss',~Q&~P),('both_hit',Q&P)]:
        m=g&h;v=L[tag]={'n':int(m.sum())}
        for k in ['DotR','CosR']:
            x=f[k];a=x[:,0];v[k]=dict(ap=a[m].mean(),loss=100*(100-a[m]).sum()/(100-a[g]).sum(),blank=int((x[m,2]==0).sum()),fp_names=int((F&m).sum()))
    return dict(paired_gap=M,strata=L,p_rate=P[g].mean(),q_rate=Q[g].mean())
if __name__=='__main__':
    from pull236 import status
    print(status()[-270:]);print(json.dumps(matched({'DotR':d['DotR'],'CosR':d['Unit']}),indent=1)); print('hit flip',int((~Q&F&g).sum()),int((Q&~F&g).sum()));print('P235',[(f.name,f.stat().st_size)for f in R.glob('*')]);
