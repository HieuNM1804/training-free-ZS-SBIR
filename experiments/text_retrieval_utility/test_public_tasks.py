"""Synthetic tests for AP, omission of literal names and the all-task decision."""
import torch

from public_tasks import average_precision, public_documents
from selector import action_choice, nondominated


class Tokens:
    def encode(self, s):
        return s.split()


def test_literal_names_and_positions():
    docs,terms,counts,pos,dropped=public_documents(
        ['a car by a lake','a lake and a lake','clear sky','flower beside lake','a carpet'],
        ['car','lake','flower'],1,Tokens())
    assert docs==[1,2,3,4] and terms.tolist()==[1,2]
    assert counts.tolist()==[2,1] and pos.tolist()==[[0,2],[2,-1]]
    assert dropped['coarse_mention']==1
    ranks=torch.tensor([[[3,1],[2,1]]])
    result=average_precision(ranks,torch.tensor([2,1]),4)
    torch.testing.assert_close(result,torch.tensor([[(1+2/3)/2,.5]],dtype=torch.float64))


def test_action_with_no_proxy_loss():
    value=torch.tensor([[[.9,.51,.5],[.3,.51,.5]]],dtype=torch.float64)
    origin=torch.tensor([[.5,.5]],dtype=torch.float64)
    weights=torch.tensor([[.8,.2]],dtype=torch.float64)
    assert action_choice(value,origin,weights).item()==1
    assert action_choice(value,origin,weights,robust=False).item()==0
    assert action_choice(value[:,:,2:],origin,weights).item()==-1
    assert nondominated(value,origin).tolist()==[[True, True,True,False]]
