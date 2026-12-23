// Usage: node analyze.mjs (requires python on PATH with numpy).
import {execFileSync} from 'node:child_process'
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
process.chdir(import.meta.dirname)
const dir='../sq_go04/',hash=x=>createHash('sha256').update(x).digest('hex')
const inputs={
 'paired.npz':'90d571c397b7c885554ab152ebd0dd1db3d79001217622e6640c72e8e51c283e',
 'run.json':'012908f7876fa6c44beaa00581e4f1f91d8107d6d3c2ef8142785deccf4e7473',
 'summary.json':'82de8370c0007906dff4fc08117d90e5d2f3baf35392894a125da3d74490df73',
 'entered_left.json':'e552a5ec00d43e161b5027224e2cda995744d2931f37fefd72402ff4d4ffd2cb'}
for(const [k,h] of Object.entries(inputs))assert.equal(hash(readFileSync(dir+k)),h)
const json=k=>JSON.parse(readFileSync(dir+k+'.json','utf8'))
const s=json('summary'),run=json('run'),ids=json('entered_left')
for(const k in run)assert.deepEqual(s[k],run[k])
const z=JSON.parse(execFileSync('python',['-c',`import numpy as np,json
with np.load('../sq_go04/paired.npz',allow_pickle=False) as z:
 print(json.dumps({k:z[k].tolist() for k in z.files}))`],{maxBuffer:2e6}))
const {sketches:q,class_ids:c,classes,modes}=z
assert.equal(s.change_reference,'Z')
assert.equal(hash(q.join('\n')),s.query_ids_sha256)
assert.equal(new Set(q).size,500)
assert.equal(ids.length,s.queries)
const sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length
const all=q.map((_,i)=>i),byClass=classes.map((_,j)=>all.filter(i=>c[i]===j))
assert.equal(classes.length,25)
byClass.forEach(a=>assert.equal(a.length,20))
const matches=[]
for(const [j,m] of modes.entries()){
 const r=s.results[m]
 for(const [k,f] of s.fields.entries()){
  const val=i=>z[f][i][j]
  assert(Math.abs(mean(all.map(val))-r.means[f])<1e-10)
  byClass.forEach((a,l)=>assert(Math.abs(mean(a.map(val))-r.class_means[classes[l]][k])<1e-10))
 }
 if(ids.every(([a,b],i)=>a.length===z.entered200[i][j]&&b.length===z.left200[i][j]))matches.push(m)
}
assert.deepEqual(matches,['query'])
const Z=modes.indexOf('Z'),Q=modes.indexOf('query'),S=modes.indexOf('same')
const owner=new Map(),freq=[new Map(),new Map()]
const rows=ids.map(([a,b],i)=>{
 assert.equal(q[i].split('/')[1],classes[c[i]])
 assert.equal(new Set([...a,...b]).size,a.length+b.length)
 ids[i].forEach((list,k)=>list.forEach(p=>{
  assert(Number.isInteger(p)&&p>=0&&p<run.coverage.photo[0])
  if(owner.has(p))assert.equal(owner.get(p),c[i])
  owner.set(p,c[i]);freq[k].set(p,(freq[k].get(p)||0)+1)
 }))
 const base=z.ap_all[i][Z]*100,d=z.ap_all[i][Q]*100-base,h=z.hits200[i][Z],net=a.length-b.length
 assert.equal(net,z.hits200[i][Q]-h)
 return {i,a,b,base,h,d,net,ds:z.ap_all[i][S]*100-base}
})
const fmt=n=>Number.isFinite(n)?n.toFixed(3):'NA',count=(a,f)=>a.filter(f).length
const neg=r=>r.d<0,pos=r=>r.d>0,loss=r=>Math.max(0,-r.d)
const repeated=(r,k=1)=>ids[r.i][k].filter(p=>freq[k].get(p)>1).length
const total=(a,f)=>sum(a.map(f)),avg=(a,f)=>mean(a.map(f))
function table(groups){
 const text=['| Group | n | Z AP | Z hits | ΔAP | AP− | AP+ | Gross AP loss | In | Out | Repeat out % | Net |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for(const [label,a] of groups){
  const out=total(a,r=>r.b.length),inside=total(a,r=>r.a.length)
  text.push('| '+[label,a.length,...['base','h','d'].map(k=>fmt(avg(a,r=>r[k]))),count(a,neg),count(a,pos),fmt(total(a,loss)),inside,out,fmt(100*total(a,r=>repeated(r))/out),inside-out].join(' | ')+' |')
 }
 return text.join('\n')
}
const groups=byClass.map((a,j)=>[classes[j],a.map(i=>rows[i])])
const seg=(name,f)=>[name,rows.filter(f)]
const effects=[['All',rows],seg('AP−',neg),seg('AP+',pos),seg('AP tie',r=>!r.d),seg('Net−',r=>r.net<0),seg('Net+',r=>r.net>0),seg('Equal, exchanged',r=>!r.net&&r.b.length),seg('No exchange',r=>!r.net&&!r.b.length),seg('Z hits = 200',r=>r.h===200),seg('Z hits < 200',r=>r.h<200)]
console.log(table(effects))
// Conditional overlap benchmark. Hold sets, strata and number of harmful queries fixed.
// Under exchangeability within each stratum any two distinct rows are both harmful
// with probability h(h-1)/(n(n-1)). No resampling or independence of photos needed.
function overlap(label,key){
 const bins=Map.groupBy(rows,key)
 let obs=0,expected=0,n=0,both=0,distinct=0,allShared=0
 const details=[]
 for(const a of bins.values()){
  const h=count(a,neg),p=h*(h-1)/(a.length*(a.length-1))
  if(!(p>0&&p<1))continue
  n+=a.length
  let o=0,e=0
  for(const [j,r] of a.entries())for(const t of a.slice(j+1)){
   const shared=count(r.b,id=>t.b.includes(id))
   if(!shared)continue
   distinct++;allShared+=shared
   if(neg(r)&&neg(t)){o+=shared;both++}
   e+=p*shared
  }
  obs+=o;expected+=e;details.push([classes[c[a[0].i]],o-e])
 }
 const loo=classes.map(name=>sum(details.filter(([cl])=>cl!==name).map(x=>x[1])))
 return '| '+[label,n,distinct,both,allShared,obs,fmt(expected),fmt(obs/expected),fmt(Math.min(...loo))+' to '+fmt(Math.max(...loo))].join(' | ')+' |'
}
const clamp=r=>c[r.i]+'_'+(r.h===200),netKey=r=>clamp(r)+'_'+Math.sign(r.net)
const overlaps=[overlap('Class',r=>c[r.i]),overlap('+ hit ceiling',clamp),overlap('+ net sign',netKey),overlap('+ Z AP bands of 25 points',r=>netKey(r)+'_'+Math.min(3,Math.floor(r.base/25)))]
const byLoss=groups.toSorted((a,b)=>total(b[1],loss)-total(a[1],loss))
const buckets=[0,25,50,75,90,95].map((lo,j,v)=>seg(`${lo}–${v[j+1]??100}`,r=>r.base>=lo&&r.base<(v[j+1]??101)))
const fTables=freq.map((f,j)=>{
 const arr=[...f.values()].sort((a,b)=>b-a)
 return '| '+[j?'Left':'Entered',sum(arr),arr.length,count(arr,x=>x===1),count(arr,x=>x>=2),arr[0],fmt(sum(arr.slice(0,10))*100/sum(arr)),fmt(sum(arr.slice(0,Math.ceil(.1*arr.length)))*100/sum(arr))].join(' | ')+' |'
})
console.log(overlaps,fTables,table(byLoss.slice(0,6)),table(buckets))
const lossShare=a=>fmt(100*total(a,loss)/total(rows,loss))
const top=rows.toSorted((a,b)=>b.b.length-a.b.length)
const worst=rows.toSorted((a,b)=>a.d-b.d)
const shareOut=a=>fmt(100*total(a,r=>r.b.length)/total(rows,r=>r.b.length))
const report=`# P04 · Sketchy Ext‑1 pilot · 500 paired evaluator outputs

The stored ID lists uniquely match **query versus Z** on all 500 ordered pairs of counts. The mode named **same** has no identifiable lists here. Its mean AP@all difference versus Z is ${fmt(avg(rows,r=>r.ds))} points. This is a retrospective description of query versus Z, with no new rankings, model inference or method selection.

The 85 net losses account for ${lossShare(rows.filter(r=>r.net<0))}% of gross AP loss. Exchanges with equal counts account for ${shareOut(rows.filter(r=>!r.net&&r.b.length))}% of exits but only ${lossShare(rows.filter(r=>!r.net&&r.b.length))}% of gross loss. Even without a changed relevant set, 49 queries lose AP. The 50 largest exit lists contain ${shareOut(top.slice(0,50))}% of exits. The 50 largest AP drops contain ${lossShare(worst.slice(0,50))}% of loss. Ties follow archive order.

AP is AP@all on 0–100. Z AP, Z hits@200 and ΔAP are means. Gross loss sums negative AP changes in absolute points. In and Out count relevant photo events across rows. Repeat out is the fraction of exits also seen exiting on another query anywhere here. Net is In minus Out. Groups across different partitions overlap.

${table(effects)}

## Initial AP and saturation

${table(buckets)}

Bands include their lower endpoint and only the last includes its upper endpoint. Z already has 200 hits for 255 queries, limiting further hit gains, while AP@all can still rise. Below that ceiling the mean gain is 1.697 points. Z AP of 75–95 shows positive changes more often than negative ones yet a negative mean. Conditioning on baseline and reusing it in the difference can induce dependence. The ceiling is a plausible constraint, with no causal attribution.

## Concentration of photo IDs

| Event | Events | IDs | Once | Repeated IDs | Max frequency | Top 10 IDs % | Top 10% IDs % |
|---|---:|---:|---:|---:|---:|---:|---:|
${fTables.join('\n')}

Top decile size rounds up. ${[...freq[1].keys()].filter(x=>freq[0].has(x)).length} IDs move both ways on different queries. Repeated exits make up 31.910% of exits on AP decreases and 35.973% on gains. These event fractions weight large lists heavily.
`
const body=report+`
## Do two harmed queries lose the same photos?

| Cumulative strata | Rows | Pairs sharing exits | Both harmed pairs | Shared exits | Both harmed exits | Expected | Ratio | Excess omitting one class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
${overlaps.join('\n')}

For every unordered within-stratum pair, count the intersection of the exit lists. An ID leaving on k queries contributes k(k−1)/2 pair events in a stratum. Under random reassignment of the h negative signs among n queries holding intersections fixed, the expectation for both harmed is the shared count times h(h−1)/[n(n−1)]. Sum over strata with 2 ≤ h < n, excluding deterministic comparisons. The last column shows the range of observed minus expected when dropping one class at a time. AP bands here have fixed width 25 points. Net sign is a post-change descriptor. The apparent excess changes substantially with stratification and coverage. The last row has only 23 harmed pairs sharing exits. It cannot establish a recurring harmful subset or rule one out. Pair counts are dependent, and these are descriptive expectations only.

## Class totals by gross loss

The first three classes account for ${lossShare(byLoss.slice(0,3).flatMap(x=>x[1]))}% of gross loss. ${count(groups,([,a])=>avg(a,r=>r.d)<0)} classes decline in mean AP. Parrot has net hit gains despite losing mean AP.

${table(byLoss)}

## Verification and limits

Run \`node analyze.mjs\` here with Node 24 and Python with NumPy on PATH. No random draws. The script checks input SHA-256, run metadata, all 12 modes × 6 global and class means within 1e-10, unique ordered sketch IDs and class paths, 20 per class, and row counts against query. It checks distinct disjoint integer photo IDs within gallery bounds per row, consistent classes across occurrences and net hit arithmetic. The ID lists have no embedded query keys. Matching is positional and cannot exclude equal-length swaps. Only relevant membership changes are available. Retained rank movement, wrong-photo substitutions, ID exposure rates and individual AP contributions cannot be recovered from these files. Use only after evaluation.

\`\`\`
${Object.entries(inputs).map(([k,v])=>v+'  '+k).join('\n')}
${s.query_ids_sha256}  ordered sketches joined by LF
${hash(readFileSync('analyze.mjs'))}  analyze.mjs
\`\`\`
`
writeFileSync('README.md',body)
console.log(hash(body),'README.md')
