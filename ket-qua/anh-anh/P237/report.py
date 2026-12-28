from choose237 import *

def delta_by_class(x,y,seed=237):
    rng=np.random.default_rng(seed);sums=np.bincount(y,x);n=np.bincount(y)
    take=rng.integers(len(n),size=(10000,len(n)))
    boot=sums[take].sum(1)/n[take].sum(1)
    return dict(delta=x.mean(),ci95=np.quantile(boot,[.025,.975]).tolist(),better_classes=int((sums>0).sum()),n_classes=len(n),better_q=int((x>0).sum()),worse_q=int((x<0).sum()))

def report(key='sensitivity237t'):
    choice=select();vals=[];datasets=[];disp={}
    for k in [0,1]:
        x,y,m=load(k,key);o,y0,_=load(k,None);a,ya,ma=load(k,'sensitivity237k2')
        assert np.array_equal(y,y0) and np.array_equal(y,ya) and m['ks']==choice
        pars=m['params'];x=x.reshape(len(y),2,len(pars),3)*100
        vals.append(x.mean(0,dtype=float));datasets.append((x,y,o[:,:,0]*100))
        for method,keep in enumerate(choice):
            old=o[:,method,0] if keep==32875 else a[:,15*method+ma['ks'].index(keep),0]
            d=x[:,method,pars.index([100,0]),0]-old*100
            disp[f'Ext{k+1}_method{method}_beta100_repeat_pp']={'mean':d.mean(),'mae':abs(d).mean(),'maxabs':abs(d).max()}
    v=np.stack(vals,axis=2);avg=v[:,:,:,0].mean(2)
    with (A/'temperature.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['metric','K','beta','T','alpha','Ext1_APall','Ext1_P100','Ext1_ties','Ext2_AP200','Ext2_P200','Ext2_ties','avg'])
        for r,method in enumerate(['dot','cos']):
            for j,(b,alpha)in enumerate(pars):w.writerow([method,choice[r],b,1/b,alpha,*v[r,j].ravel(),avg[r,j]])
            for target,eligible in [('beta',[i for i,p in enumerate(pars)if not p[1]]),('rank',[i for i,p in enumerate(pars)if p[0]==100])]:
                j=max(eligible,key=lambda idx:avg[r,idx]);d={'K':choice[r],'beta_alpha':pars[j],'scores':v[r,j].tolist(),'avg':avg[r,j]}
                for k,(x,y,base) in enumerate(datasets):
                    d[f'Ext{k+1}_vs_full']=delta_by_class(x[:,r,j,0]-base[:,r],y)
                disp[method+'_'+target]=d
    (A/'summary.json').write_text(json.dumps(disp,indent=2,default=float));print(json.dumps(disp,indent=2,default=float))
if __name__=='__main__':report()

