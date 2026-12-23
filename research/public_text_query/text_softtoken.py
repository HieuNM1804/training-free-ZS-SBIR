"""Forward-only sketch-conditioned lexical tokens through frozen CLIP text."""
import torch
from torch.nn.functional import normalize,adaptive_avg_pool1d
from text_spectral import TextSpectral

class TextSoftToken(TextSpectral):
    def __init__(self,encoder,words,geometry='joint_4x1x2',spectral='spectral_0.25x0.1',**unused):
        super().__init__(encoder,words,geometry=geometry)
        self.encoder=encoder;self.model=encoder.model
        power,floor=map(float,spectral.split('_')[1].split('x'))
        self.scale=(self.spectrum+floor*self.spectrum.max()).pow(-power/2)
        self.atoms=normalize(self.dictionary_coordinates*self.scale,dim=-1)
        ids=encoder.tokenizer(words).cuda();lengths=ids.argmax(-1)
        self.lexical={}
        for slots in [1,2,4]:
            self.lexical[slots]=torch.stack([adaptive_avg_pool1d(self.model.token_embedding(row[1:end]).T,slots).T for row,end in zip(ids,lengths)])
        self.prefix=encoder.tokenizer(['a photo of a']).cuda()[0,:5]
        self.period=encoder.tokenizer(['.']).cuda()[0,1]
        fixture=encoder.tokenizer(['a photo of a dog.']).cuda()
        fixture_batch=torch.zeros(128,77,dtype=fixture.dtype,device=fixture.device)
        fixture_batch[:1]=fixture
        expected=normalize(self.model.encode_text(fixture_batch).float(),dim=-1)[:1]
        actual=self.forward_embeddings(self.model.token_embedding(fixture),int(fixture.argmax(-1)))
        assert torch.allclose(expected,actual,atol=1e-6,rtol=1e-6)

    def forward_embeddings(self,x,end):
        m=self.model
        count=len(x)
        assert 0<count<=128
        padded=torch.zeros(128,77,x.shape[-1],dtype=x.dtype,device=x.device)
        padded[:count]=x
        x=padded
        x=m.transformer((x+m.positional_embedding).permute(1,0,2)).permute(1,0,2)
        return normalize((m.ln_final(x)[:,end]@m.text_projection).float(),dim=-1)[:count]

    @torch.inference_mode()
    def variants(self,sketches):
        axis=self.source_axis;common=self.common_axis
        q=normalize(sketches.double()-(sketches.double()@axis)@axis.T,dim=-1)
        q=normalize(q-(q@common)@common.T,dim=-1)@self.basis
        q=normalize(q*self.scale,dim=-1)
        scores,ids=(q@self.atoms.T).topk(16,dim=-1);weights=(30*scores).softmax(-1).float()
        outputs={}
        for slots,bank in self.lexical.items():
            selected=getattr(self,'selected_name',None)
            if selected and slots!=int(selected.split('_')[1].split('x')[0]):continue
            rows=[];end=6+slots
            for lo in range(0,len(q),128):
                count=len(q[lo:lo+128]);tokens=torch.zeros(count,77,dtype=torch.long,device=q.device)
                tokens[:,:5]=self.prefix;tokens[:,5+slots]=self.period;tokens[:,end]=49407
                x=self.model.token_embedding(tokens)
                x[:,5:5+slots]=(weights[lo:lo+128,:,None,None]*bank[ids[lo:lo+128]]).sum(1)
                rows.append(self.forward_embeddings(x,end))
            text=torch.cat(rows).double()
            for rank in [0,2]:
                if selected and selected!=f'softtoken_{slots}x{rank}':continue
                axes=self.target_axes[:,:rank]
                outputs[f'softtoken_{slots}x{rank}']=normalize(text-(text@axes)@axes.T,dim=-1).float()
        return outputs
