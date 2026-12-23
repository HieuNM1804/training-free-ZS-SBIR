"""Query-selected shape clauses produce a single continuous text embedding."""
import torch
from torch.nn.functional import normalize
from text_posterior import TextPosterior

class TextCaption(TextPosterior):
    clauses=['',' with a round shape',' with a long narrow shape',' with a curved shape',
             ' with a rectangular shape',' with a triangular shape',' with a symmetrical shape',' with a pointed end']

    def __init__(self,encoder,words,source_rank=32,target_rank=1,posterior_key='posterior_16x30'):
        super().__init__(encoder,words,source_rank,target_rank)
        self.posterior_key=posterior_key
        source=encoder.encode(['a sketch of a '+w+c+'.' for w in words for c in self.clauses]).double()
        target=encoder.encode(['a photo of a '+w+c+'.' for w in words for c in self.clauses]).double()
        axes=self.axes[:,:source_rank]
        source=source-(source@axes)@axes.T
        self.caption_source=normalize(source-(source@self.common_axis)@self.common_axis.T,dim=-1)
        axes=self.target_axes[:,:target_rank]
        self.caption_target=normalize(target-(target@axes)@axes.T,dim=-1).reshape(len(words),len(self.clauses),512)

    @torch.inference_mode()
    def variants(self,sketches):
        count,temperature=map(int,self.posterior_key.split('_')[1].split('x'))
        output={'caption_plain':self.encode_choice(sketches,self.posterior_key)}
        selected=[];joint=[]
        for batch in sketches.split(128):
            q=self.prepare_query(batch)
            noun_scores=q@self.dictionary.T
            shape_scores=(q@self.caption_source.T).reshape(len(q),len(self.words),len(self.clauses))
            best_shape=shape_scores.argmax(-1)
            for scores,collector in [(noun_scores,selected),(shape_scores.max(-1).values,joint)]:
                values,ids=scores.topk(count,dim=-1)
                shapes=best_shape.gather(1,ids)
                text=self.caption_target[ids,shapes]
                weights=(temperature*values).softmax(-1)
                collector.append(normalize((weights[:,:,None]*text).sum(1),dim=-1).float())
        output['caption_selected']=torch.cat(selected)
        output['caption_joint']=torch.cat(joint)
        return output
