"""Check each randomization against its own null using direct pair counts."""
from .role_sourceidentity_report import calc,perm,np
from itertools import permutations

def brute(s,x,y):
    sets=[x[s==i] for i in range(3)]
    return np.array([np.mean([np.mean([h[i]==h[j] for i,j in permutations(range(len(h)),2)]) for h in sets]),np.mean([(sets[i][:,None]==sets[j]).mean() for i,j in permutations(range(3),2)]),np.mean([(sets[i]==y[i]).mean() for i in range(3)]),np.mean([(sets[i]==y[j]).mean() for i,j in permutations(range(3),2)])])

def run():
    rng=np.random.default_rng(42)
    for trial in range(50):
        s=np.array([0,0,1,1,1,2,2]);a=rng.integers(0,4,len(s));g=rng.integers(0,4,3)
        b,c=calc(a[:,None],g[:,None],s,4);assert np.allclose(b,brute(s,a,g))
        seed=np.random.default_rng(trial);p=perm(a,s,4,c,seed);seed=np.random.default_rng(trial)
        sh=seed.permuted(np.tile(a,(100,1)),axis=1);ph=seed.permuted(np.tile(np.arange(3),(100,1)),axis=1)
        for i in range(5):
            qq=brute(s,sh[i],g);qg=brute(s,a,g[ph[i]])
            assert np.allclose(p[:,i],[qq[0]-qq[1],qg[2]-qg[3]])
    print('50 observed counts and 250 paired permutations passed')

if __name__=='__main__':run()
