// Evaluator only. Each stream retains its original order, including tied photo scores.
#include <algorithm>
#include <cstdint>
#include <vector>
using std::vector;
using std::min;
using std::max;

static bool solve(int n,int K,const uint8_t *hit,const uint8_t *bit,
                  int16_t *permutation,double *opt) {
    vector<int> row[2], pos[2];
    pos[0].push_back(0);
    pos[1].push_back(0);
    for (int k=0;k<n;k++) {
        int g=bit[k];
        if (g<0 || g>1 || hit[k]>1) return false;
        row[g].push_back(k);
        if (hit[k] && (int)row[g].size()<=K) pos[g].push_back(row[g].size());
    }
    int p=pos[0].size()-1,q=pos[1].size()-1;
    for (int g=0;g<2;g++) pos[g].push_back(min(K,(int)row[g].size())+1);
    vector<double> prev(q+1,-1.),curr(q+1,-1.);
    vector<uint8_t> path((p+1)*(q+1));
    int best_i=-1,best_j=-1;
    double best=-1.;
    for (int i=0;i<=p;i++) {
        for (int j=0;j<=q;j++) {
            int r=pos[0][i]+pos[1][j];
            if (r>K) break;
            double up=i?prev[j]:-1., left=j?curr[j-1]:-1.;
            int last=left>up;
            path[i*(q+1)+j]=last;
            curr[j]=r?max(left,up)+double(i+j)/r:0.;
            if (pos[0][i+1]+pos[1][j+1]-2>=K) {
                double ap=r?curr[j]/(i+j):0.;
                if (ap>best) { best=ap; best_i=i; best_j=j; }
            }
        }
        curr.swap(prev);
    }
    if (best<0 || best>1.0000000001) return false;
    vector<int> events;
    int i=best_i,j=best_j;
    while (i+j>0) {
        int k=path[i*(q+1)+j];
        events.push_back(k);
        if (k) --j;
        else --i;
        if (i<0 || j<0) return false;
    }
    int used[2]={},taken[2]={},out=0;
    auto pop=[&](int k){permutation[out++]=(int16_t)row[k][used[k]++];};
    for (auto it=events.rbegin();it!=events.rend();++it) {
        int k=*it;
        int end=pos[k][++taken[k]];
        while (used[k]<end) pop(k);
    }
    // Prefer original order when filling with negatives or appending unused suffixes.
    while (out<n) {
        int next[2]={n,n};
        for (int g=0;g<2;g++) if (used[g]<(int)row[g].size()) {
            int idx=row[g][used[g]];
            if (out>=K || !hit[idx]) next[g]=idx;
        }
        if (min(next[0],next[1])>=n) return false;
        pop(next[1]<next[0]);
    }
    double value=0.,base=0.;
    int seen=0,seen0=0,prior[2]={-1,-1};
    for (int k=0;k<n;k++) {
        int a=permutation[k];
        if (a<0 || a>=n || prior[bit[a]]>=a) return false;
        prior[bit[a]]=a;
        if (k<K && hit[a]) value+=double(++seen)/(k+1);
        if (k<K && hit[k]) base+=double(++seen0)/(k+1);
    }
    if (seen) value/=seen;
    if (seen0) base/=seen0;
    if (value+1.e-12<best || value>best+1.e-12 || base>best+1.e-12) return false;
    if (base==best) for (int k=0;k<n;k++) permutation[k]=(int16_t)k;
    *opt=best*100.;
    return true;
}

extern "C" int interleave(int queries,int n,int K,const uint8_t *hit,
                 const uint8_t *bit,int16_t *perm,double *opt,int threads) {
    if (n>32767 || n<K || K<1 || queries<1) return -1;
    int errors=0;
    #pragma omp parallel for schedule(dynamic,8) num_threads(threads) reduction(+:errors)
    for (int u=0;u<queries;u++) {
        int64_t s=int64_t(u)*n;
        if (!solve(n,K,hit+s,bit+s,perm+s,opt+u)) errors++;
    }
    return errors;
}
