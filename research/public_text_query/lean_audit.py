"""Exhaustive score comparisons; evaluator-side only."""
import json,time,torch

@torch.inference_mode()
def audit_scores(original,lean,queries,path):
    started=time.time();maximum=0.;single_error=0.;order_error=0.;count=0
    for lo in range(0,len(queries),128):
        batch=queries[lo:lo+128]
        expected=original.score(batch);actual=lean.score(batch)
        maximum=max(maximum,float((actual-expected).abs().max()))
        assert torch.equal(actual,expected),'Compiled score mismatch'
        reverse=lean.score(batch.flip(0)).flip(0)
        order_error=max(order_error,float((actual-reverse).abs().max()))
        assert torch.equal(actual,reverse),'Order dependence'
        for i in range(len(batch)):
            singleton=lean.score(batch[i:i+1])
            error=float((singleton-actual[i:i+1]).abs().max())
            single_error=max(single_error,error)
            assert torch.equal(singleton,actual[i:i+1]),'Singleton dependence'
        count+=len(batch)
        if lo%1280==0:
            progress={'checked_queries':count,'total_queries':len(queries),'seconds':time.time()-started}
            path.write_text(json.dumps(progress));print('AUDIT_PROGRESS',progress,flush=True)
    assert lean.score(queries[:0]).shape==(0,lean.gallery_size)
    return {'all_queries_score_max_error':maximum,'singleton_score_max_error':single_error,
            'reversed_batch_score_max_error':order_error,'checked_queries':count,
            'audit_seconds':time.time()-started,'empty_query_batch_supported':True}
