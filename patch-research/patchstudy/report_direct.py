"""Export full-gallery KD checks separately from label-based and held-out diagnostics."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
STUDIES={
    'fp_probe':('f42b7d6f','fp_raw','fp_raw'),
    'fp_word_probe':('4c61957f','p376_raw','p376_four'),
    'patch_conditioning':('b66bbf70','p376_raw','p376_four'),
    'gap_bound':('812b4044','raw','four'),
    'ink_scale':('48e237bd','p376_raw','p376_four'),
    'stroke_spacing_grade':('6b530046',None,None),
    'one_rival':('d32ce3e1',None,None),
    'shared_occlusion':('36b9bb26','raw_base',None),
    'matched_grade':('df057b9c',None,None),
    'canvas_span':('526bdb9b','fp_raw','fp_four'),
}
COMMON={'fp_raw','fp_two','fp_four','p376_raw','p376_four'}
HEADER=['experiment','revision','split','queries','mAP_cutoff','P_at','row','status','mAP','P_at_K_pct',
        'no_hit_at_200_pct','mean_first_hit_rank','mean_hits_at_200','family_baseline','delta_vs_family',
        'control','delta_vs_control','KD_max_abs_error','source']


def row_info(name,k,base,ctrl):
    if k in COMMON:
        return ('baseline',k.split('_')[0]+'_raw',None)
    if name=='matched_grade':
        family=k.split('_')[0]
        return ('test' if k=='p376_cross' else 'control',family+'_raw',
                'p376_four' if k in ('p376_cross','p376_even') else None)
    if name=='canvas_span':
        if k=='p376_log':return ('baseline',None,None)
        return ('test' if k.startswith('span_') else 'control',base,'fp_raw' if k=='span_raw' else ctrl)
    if name=='gap_bound':return ('baseline','raw',None)
    if name=='one_rival':
        if k in ('raw','four'):return ('baseline','raw',None)
        kind='control' if k.endswith('_suppress_top') else 'ORACLE_ONLY'
        return (kind,'raw',k.split('_')[0])
    if name=='stroke_spacing_grade':
        b=k.split('_')[0]
        return ('test' if k==b+'_mix' else 'control',b+'_raw',b+'_four')
    if name=='shared_occlusion':
        if k.endswith('_base'):return ('baseline',base,None)
        return ('test' if k.endswith('_joint') else 'control',base,k.split('_')[0]+'_base')
    if name=='fp_probe':return ('test' if k=='paint_pick' else 'control',base,'near' if k!='near' else None)
    test={'fp_word_probe':'word_pick','patch_conditioning':'winner'}
    return ('test' if k==test[name] else 'control',base,ctrl)


def rows(oracle):
    for name,(rev,base,ctrl) in STUDIES.items():
        for j,n in [(1,14179),(2,12694)]:
            src=f'{name}_{j}.json'
            d=json.loads((HERE/src).read_bytes())
            m=d['metrics']
            assert set(d['kd'])==set(m)
            for k,v in m.items():
                kind,b,c=row_info(name,k,base,ctrl)
                if (kind=='ORACLE_ONLY')!=oracle:continue
                kd=d['kd'][k]
                assert len(v)==5 and kd['n']==n and kd['err']<0.001
                assert max(abs(a-bb) for a,bb in zip(kd['mean'],v))<.001
                diff=lambda ref:round(v[0]-m[ref][0],6) if ref and k!=ref else ''
                yield [name,rev,f'Ext-{j}',n,'all' if j==1 else '200',100*j,k,kind,
                       *[round(z,6) for z in v],b,diff(b),c or '',diff(c),round(kd['err'],9),src]


if __name__=='__main__':
    for oracle,file in [(False,'direct_scores.csv'),(True,'one_rival_oracles.csv')]:
        result=list(rows(oracle))
        with (HERE/file).open('w',newline='',encoding='utf8') as out:
            writer=csv.writer(out,lineterminator='\n')
            writer.writerow(HEADER)
            writer.writerows(result)
        print(file,len(result))
