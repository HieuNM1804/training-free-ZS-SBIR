"""Export verified full-gallery scores on unmodified inputs. Exclude all label-based oracle rows."""
from pathlib import Path
import csv,json

HERE=Path(__file__).resolve().parent
# Explicit rows only. 'four' in patch_quartets denotes four patches from the original sketch.
SOURCES=[
 ('error_triad','65de2665','fp',('fp','p376')),
 ('canvas_span','526bdb9b','fp_raw',('fp_raw','span_raw')),
 ('routing_grade','9c2416aa','fp',('fp','native_q','uniform','fp_one','native_one','near')),
 ('coalition_grade','173a0c1e','fp',('fp','peer','shuffled','ends')),
 ('patch_quartets','0e59a836','fp',('fp','near_two','four','cohesive','opposite')),
 ('patch_orientation','aecdf382','fp',('fp','real','rotate','reverse')),
 ('self_grade','c9919a8a','fp',(
    'fp','qk_sketch','qk_photo','qk_both','diag_qk',
    'qq_sketch','qq_photo','qq_both','diag_qq',
    'kk_sketch','kk_photo','kk_both','diag_kk',
    'vv_sketch','vv_photo','vv_both','diag_vv',
    'qk_sum_sketch','qk_sum_photo','qk_sum_both','diag_qk_sum')),
 ('reciprocal_grade','cb223c4c','fp',('fp','reciprocal','all_sketch','shift','photo','count')),
 ('heldout_grade','45e85620','fp',('fp','max_patch','self','in_sample','heldout')),
 ('marginal_grade','65fc5930','fp',('fp','most','least','near')),
 ('visual_codes','c0c72b6c','fp',('fp','visual','sign','linear','rotation','fixed_text','p376')),
 ('local_envelope','0eca4b98','p376',('fp','p376','envelope','fp_only','patch_only','max_logit','mean')),
 ('term_ranks','d6095d03','p376',('fp','p376','product','fp_rank','shuffle','logit','tail')),
 ('photo_retention','b4c410e0','p376',('fp','p376','retain','fp_words','common','shuffle','order')),
 ('sketch_contrast','2effbcfe','p376',('fp','p376','contrast','sharp','shuffle','fp_control','order')),
 ('signed_cap','1900bb99','fp',('fp','p376','cap','original','reverse','shuffled','mean','g')),
 ('canvas_source','06f1f19f','fp',('fp','p376','axis','space','both','norm','axis_norm','space_norm','full')),
 ('canvas_controls','3a70d7de','fp',('fp','p376','white','black','gray','position','noise','permuted')),
 ('sketch_reconstruction','55378a32','fp',('fp','p376','sketch','value','photo','rotated')),
 ('tail_weight_limit','02522715','p376',('fp','p376','head','tail')),
 ('fp_projection_loss','b9779c31','fp',('fp','p376','complete','random','pre','null','flat')),
 ('patch_agreement','a611cf12','fp',('fp','p376','local','full','shuffled','norm','near')),
 ('fp_shared_write','6770f2fd','fp',('fp','p376','remove','value','attention','omit_mlp','shared','center_all'))]


def report():
    for j,n in [('1',14179),('2',12694)]:
        common={}
        for tag,rev,base,names in SOURCES:
            src=f'{tag}_{j}.json'
            d=json.loads((HERE/src).read_bytes())
            for h in ('photo'+j+'.npy','ce_tokens'+j+'.npy'):
                now=d['inputs'][h]
                assert now==common.setdefault(h,now)
            m=d['metrics']
            for key in names:
                a=m[key]
                kd=d['kd'][key]
                assert len(a)==5 and kd['n']==n and kd['err']<.001
                assert max(abs(x-y) for x,y in zip(kd['mean'],a[:2]))<.001
                change='' if key in (base,'p376','fp') else round(a[0]-m[base][0],6)
                label='mean_four_patches' if key=='four' else key
                yield [tag,rev,'Ext-'+j,n,'all' if j=='1' else 200,100*int(j),label,
                       *[round(x,6) for x in a],base,change,round(kd['err'],9),src]


if __name__=='__main__':
    rows=list(report())
    with (HERE/'original_scores.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['study','revision','split','queries','mAP_cutoff','K','method','mAP','P_at_K_pct',
                    'no_hit_at_200_pct','mean_first_hit_rank','mean_hits_at_200','baseline','delta_vs_study_baseline',
                    'max_KD_error','source'])
        w.writerows(rows)
    print(len(rows),'full-gallery rows')
