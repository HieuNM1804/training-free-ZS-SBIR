"""Export the two verified reports. Oracle flags explicitly separate label-assisted scores."""
import json,csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CLEAN={'fp','p376','q_top1','fp_text','fp_top1','near_visual','near_text','near_top1'}


def rows():
    for j in '12':
        report=json.loads((ROOT/f'oracle_text_report_{j}.json').read_text())
        score=json.loads((ROOT/f'oracle_text_scores_{j}.json').read_text())
        assert score['cache']==report['cache_sha'] and score['inputs']==report['inputs']
        for scope,tables in report['report'].items():
            tab=tables['all']
            for name,v in tab['metrics'].items():
                d=v[0]-tab['metrics']['p376'][0]
                ci=tab['paired'].get(name+'_minus_p376')
                bounds=['',''] if ci is None else [round(x,6) for x in ci[0][1:]]
                kind='label_free' if name in CLEAN else 'oracle'
                if name in report['kd']['full']['official'] and scope=='full':
                    kd=report['kd']['full']['official'][name]
                    assert kd['n']==tab['n'] and kd['max_abs']<.001
                    assert max(abs(a-b) for a,b in zip(v,kd['mean']))<.001
                yield [j,scope,kind,name,tab['n'],'all' if j=='1' else 200,100*int(j),
                       *[round(x,6) for x in v],round(d,6),*bounds]


if __name__=='__main__':
    with (ROOT/'oracle_text_summary.csv').open('w',newline='',encoding='utf-8') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['split','gallery','selection','method','queries','map_cutoff','K','mAP',
                    'P_at_K_pct','no_hit_200_pct','first_hit_rank','hits_200','delta_to_P376',
                    'low_if_paired','high_if_paired'])
        w.writerows(rows())
