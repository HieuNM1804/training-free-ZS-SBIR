"""Portable audit of aggregated results; Python standard library only."""
from pathlib import Path
import json
import hashlib
from math import isclose

ROOT=Path(__file__).resolve().parent
JOBS='cr_propose cr_ballot cr_qgrank cr_grade cr_classes cr_copies cr_verify cr_minority cr_blank cr_partition'.split()
CACHE='gallery_fp ce_cache ce_native ce_language'.split()

def read(job,j=''):
    name=f'{job}_{j}.json' if j else job+'.json'
    return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))

def same(x,y,tol=3e-5):
    assert isclose(x,y,rel_tol=0,abs_tol=tol),(x,y)

def verify_sources():
    done=set()
    for tag in CACHE+JOBS:
        d=read(tag)
        assert d['tag']==tag
        for folder,key in [(ROOT,'files'),(ROOT.parent/'ab_src','base')]:
            for name,h in d[key].items():
                path=folder/name
                data=path.read_text(encoding='utf-8-sig').encode()
                assert hashlib.sha256(data).hexdigest()==h,str(path)
                if path.suffix=='.py':compile(data,name,'exec')
                done.add(path)
    print(len(done),'frozen files across',len(CACHE+JOBS),'manifests')

def verify(j,hashes):
    for tag in JOBS:
        raw=json.dumps(read(tag,j),allow_nan=False).encode()
        assert hashlib.sha256(raw).hexdigest()==hashes[f'{tag}_{j}.json']
    p,ballot,base,ev,cl,dup,replay,stab,blank,part=(read(tag,j) for tag in JOBS)
    n,g=p['n'],p['g']
    assert (n,g)=={'1':(14179,17100),'2':(12694,12552)}[j]
    assert max(p['geometry_max'])<5e-6
    assert p['seeds']==[42,43,44]
    assert replay['full']['kd_n']==n and max(replay['full']['kd_max_diff'])<.001
    assert len(ev['columns'])==7 and ev['methods']==['real','mix','raw','raw_mix','fp','qg','drop']
    assert g==dup['all'] and dup['distinct']<=g
    assert len(cl['columns'])==14
    for panel in ('full','a','b'):
        assert replay[panel]['sampled_orders']==168 and replay[panel]['new_hit_checks']==3*n
        assert len(base[panel])==64 and len(ballot[panel]['sha'])==64
        assert p[panel]['k']==(200 if panel=='full' else 100)
    for panel in ('full','ab','ba'):
        k=200 if panel=='full' else 100
        for cohort in ('all','miss','both'):
            r=ev[panel][cohort]
            cc=cl[panel][cohort]
            assert r['n']==cc['n']
            if cohort=='all':assert r['n']==n
            if cohort=='miss':
                if panel=='full':
                    assert r['n']==read('ce_pairauc',j)['miss_both']['n']
                    same(r['means'][5][2],0)
                else:assert r['n']==read('ce_source',j)[panel]['source']['n']
            if panel!='full':
                for name in ['direct','center']:
                    z=dup[panel][name][cohort]
                    assert z['n']==r['n']
                    for idx,ref in enumerate((1,4)):
                        same(z['new_hits'][0]-z['new_hits'][ref],z['vs_mix_fp'][idx][0])
            for name in [cohort]+([] if panel=='full' else [cohort+'_centers']):
                z=ev[panel][name]
                vals=z['means']
                assert z['n']==r['n']
                assert len(vals)==7 and all(len(row)==7 for row in vals)
                for row in vals:
                    same(row[2]-vals[5][2],row[3]-row[4])
                    assert all(0<=x<=100.001 for x in row)
                for i,c in enumerate([3,4]):
                    same(vals[0][c],100*z['hit_sum'][i]/(z['n']*k))
                for idx,ref in enumerate((1,4)):
                    same(vals[0][3]-vals[ref][3],z['vs_mix_fp'][idx][0])
                    same(vals[0][0]-vals[ref][0],z['ap_vs_mix_fp'][idx][0])
                    same(vals[2][3]-vals[[3,4][idx]][3],z['raw_vs_mix_fp'][idx][0])
                same(vals[0][0]-vals[5][0],z['ap_vs_qg'][0])
            for idx,method in [(0,'excess'),(2,'raw')]:
                h=cc['top_k_lead'][method]
                for off,kind in enumerate(['real','mix']):
                    same(h[kind][0],r['means'][idx+off][5])
                    same(sum(h[kind][:3]),100)
            for key in ['real','mix']:
                same(cc['class_lead'][key][0],cc['pairs'][key][4])
                same(sum(cc['class_lead'][key][:3]),100)
            for i,line in enumerate(cc['pairs']['diff95']):
                same(line[0],cc['pairs']['real'][i]-cc['pairs']['mix'][i])
            both=cl['repeat'][cohort]
            for key in ['class_lead','top_k_lead']:
                v=both[key] if key=='class_lead' else both[key]['excess']
                for kind in ['real','mix']:
                    assert v[kind][3]<=v[kind][0]+1e-6 and v[kind][4]<=v[kind][1]+1e-6
        print('Ext-'+j,panel,'D vs rotations, FP',ev[panel]['miss']['vs_mix_fp'])
    for i in (0,1):
        same(ev['full']['all']['means'][0][i],replay['full']['kd'][i],.001)
        same(ev['full']['all']['means'][4][i],read('ce_base',j)['fp'][i],.005)
        same(ev['full']['all']['means'][5][i],read('ce_minimal',j)['qg'][i],.005)
    full=all(x[1]>0 for x in ev['full']['miss']['vs_mix_fp'])
    halves=all(x[0]>0 for p in ('ab','ba') for x in ev[p]['miss']['vs_mix_fp'])
    centers=all(x[0]>0 for p in ('ab','ba') for x in ev[p]['miss_centers']['vs_mix_fp'])
    for src in ('full','a','b'):
        for group,v in stab[src].items():
            m=ev[{'full':'full','a':'ab','b':'ba'}[src]][group]
            assert m['n']==v['n']
            assert 0<=v['uncontested']<=v['n2']-v['opposed']<=v['n2']<=v['n1']<=v['n']
            x=v['real']
            for idx,col in [(0,'n1'),(1,'n2'),(7,'opposed'),(8,'uncontested')]:
                same(x[idx],100*v[col]/v['n'])
            same(x[1]-x[3],x[10])
            same(x[10],v['over_random'][0])
            for i,ci0 in enumerate(v['diff95']):
                same(x[i]-v['mix'][i],ci0[0])
    for group in ('all','miss','both'):
        v=part[group]
        b=blank['full'][group]
        assert b['white'][0]+b['drawn'][0]==49*b['n']
        assert v['wrong']==b['wrong'] and v['n']==b['n']==ev['full'][group]['n']
        same(v['wrong']*100/v['n'],cl['full'][group]['class_lead']['real'][1])
        assert v['same_ink_more']+v['same_ink_less']+v['same_ink_equal']==v['wrong']
        same(sum(v['gap_share']),100)
        for i,k in enumerate(v['gap_counts']):
            same(v['gap_share'][i],k*100/sum(v['gap_counts']))
        for label in ['winning','truth','matched_winning','matched_truth']:
            z=v[label]
            same(sum(z['share']),100)
            same(100-z['share'][2]-z['base'],z['vs_count'][0])
            if 'mix' in z:
                same(sum(z['mix']),100)
                same(z['mix'][2]-z['share'][2],z['vs_mix'][0])
    for side in ['full','a','b']:
        for count,votes in zip(blank[side]['flat_patch_counts'],blank[side]['flat_patch_ids']):
            assert sum(count)==len(votes)==49
            assert [votes.count(i-1) for i in range(len(count))]==count
    print('Pass full, halves, center transfer:',full,halves,centers)
    return full and halves and centers

if __name__=='__main__':
    verify_sources()
    report=read('cr_manifest')
    checks=[verify(j,report['sha256']) for j in '12']
    print('Both splits meet promotion criteria:',all(checks))
