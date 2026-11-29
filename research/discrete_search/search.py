"""Finite discrete noun-sequence search with a fixed frozen text encoder."""
import torch

def search_descriptions(source,bank,candidates,beam_width=4,max_length=3):
    beams=[[tuple([int(i)]) for i in ids] for ids in candidates]
    best=[];best_scores=[];history={};source_scores={}
    for length in range(1,max_length+1):
        if length>1:
            expanded=[]
            for row,ids in zip(beams,candidates):
                expanded.append(sorted(set(seq+(int(i),) for seq in row for i in ids if int(i) not in seq)))
            beams=expanded
        sequences=[seq for row in beams for seq in row]
        encoded=bank.get(sequences,'drawing')
        offset=0;next_beams=[];stage=[];stage_scores=[]
        for index,row in enumerate(beams):
            scores=encoded[offset:offset+len(row)]@source[index]
            offset+=len(row)
            ids=scores.argsort(descending=True)[:beam_width].tolist()
            next_beams.append([row[j] for j in ids])
            chosen=row[ids[0]];value=float(scores[ids[0]])
            if length==1:best.append(chosen);best_scores.append(value)
            elif value>best_scores[index]:best[index]=chosen;best_scores[index]=value
            stage.append(best[index]);stage_scores.append(best_scores[index])
        beams=next_beams;history[str(length)]=stage
        source_scores[str(length)]=torch.tensor(stage_scores)
    assert all(torch.all(source_scores[str(i)]>=source_scores[str(i-1)]-1e-6) for i in range(2,max_length+1))
    return history,source_scores
