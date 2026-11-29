import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from net.model_cart import CartFreModule
from net.model_original import LayerNorm
from experiments.star_encoder_transfer.model import AdaIR as Source
from .operators import ConditionedBlock,FrequencyAggregation,StateUpdate,structure_descriptor

ARMS = ('frequency','decoder','joint')
PREFIX = 'structure_guided_decoder_'
VERSION = 1


class StructuredFre(CartFreModule):
    def __init__(self, previous):
        dim = previous.para1.shape[0]
        super().__init__(dim,previous.channel_cross_l.num_head,previous.channel_cross_l.q.bias is not None,
                         previous.conv1.in_channels,'mask',64)
        self.load_state_dict(previous.state_dict(),strict=True)
        self.aggregation = FrequencyAggregation(previous)
        # No permanently active legacy fusion, compatibility gates, or experts.
        for name in ('frequency_refine','channel_cross_agg','conv','score_gen','rate_conv'):
            delattr(self,name)

    def forward(self, image, feature, history=None, mode='native'):
        rgb = F.interpolate(image,feature.shape[-2:],mode='bilinear',align_corners=False)
        high,low = self.fft(rgb)
        high = self.channel_cross_l(high,feature); low = self.channel_cross_h(low,feature)
        output,state = self.aggregation(feature,low,high,history,mode)
        return output*self.para1+feature*self.para2,state


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+'joint',source_state=None,**kwargs):
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS:raise ValueError('No baseline/control training arm in this study')
        super().__init__(*args,configuration='star_encoder_transfer_l2_joint',**kwargs)
        if source_state is not None:super().load_state_dict(source_state,strict=True)
        self.structure_arm = arm
        self.audit_mode = 'native'
        self.frequency_replaced = arm in ('frequency','joint')
        self.decoder_replaced = arm in ('decoder','joint')
        dims = [getattr(self,f'fre{i}').para1.shape[0] for i in (1,2,3)]
        self.state_transitions = nn.ModuleList([nn.Conv2d(dims[0],dims[1],1),
            nn.Conv2d(dims[1],dims[2],1),nn.Identity()])
        if self.frequency_replaced:
            for i in (1,2,3):setattr(self,f'fre{i}',StructuredFre(getattr(self,f'fre{i}')))
        else:
            self.state_seeds = nn.ModuleList([nn.ModuleDict({'norm':LayerNorm(d,'WithBias'),
                'state_update':StateUpdate(d)}) for d in dims])
        if self.decoder_replaced:
            for name in ('decoder_level3','decoder_level2','decoder_level1'):
                setattr(self,name,nn.ModuleList([ConditionedBlock(block) for block in getattr(self,name)]))
        self.state_heads = nn.ModuleDict({name:nn.Conv2d(d,2,1) for name,d in
            zip(('fre1','fre2','fre3','decoder1'),dims+[dims[-1]])})
        # The frequency-only arm has no learned final-resolution state. Do not
        # introduce an unused trainable head or secretly modify its decoder.
        if not self.decoder_replaced:del self.state_heads['decoder1']
        self.register_buffer('_structure_decoder_version',torch.tensor(VERSION))
        self.register_buffer('_structure_decoder_arm',torch.tensor(ARMS.index(arm)))
        for name,p in self.named_parameters():
            p.requires_grad_(not self.is_permanently_frozen_parameter(name))

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if (int(state_dict.get('_structure_decoder_version',-1)) != VERSION
                or int(state_dict.get('_structure_decoder_arm',-1)) != ARMS.index(self.structure_arm)):
            raise RuntimeError('Need native structure-guided checkpoint; use source_state= for migration')
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def _check_parent_markers(self,state,prefix):
        # The inherited native loader validates TKSA recursively. Its tensor
        # moved under attn.core only in the decoder-replacement arms. Source
        # loading occurs BEFORE replacement and retains the old exact key.
        native = prefix+'_structure_decoder_version' in state
        conditioned = native and int(state.get(prefix+'_structure_decoder_arm',-1)) != ARMS.index('frequency')
        key = prefix+'decoder_level1.2.attn.'+('core.' if conditioned else '')+'sparse_progress'
        if (int(state.get(prefix+'_soft_tksa_arm',-1))!=0
                or int(state.get(prefix+'_soft_tksa_version',-1))!=1
                or float(state.get(key,-1))!=1.):
            raise RuntimeError('Trained soft bands and single full TKSA must remain enabled')

    def is_adapter_parameter(self,name):
        if (name.startswith(('state_transitions.','state_heads.','state_seeds.'))
                or '.state_update.' in name or '.aggregation.' in name):return True
        # Preserve the original fine-tuning groups of the copied backbone,
        # Star filters, soft cutoffs and TKSA mixture parameters.
        return super().is_adapter_parameter(name.replace('.attn.core.','.attn.'))

    def is_permanently_frozen_parameter(self,name):
        return super().is_permanently_frozen_parameter(name)

    def set_structure_audit_mode(self,mode):
        if mode not in ('native','structure_off','no_history','shuffle_history'):raise ValueError(mode)
        self.audit_mode = mode

    def _frequency(self,index,image,feature,history):
        module = getattr(self,f'fre{index}')
        if self.frequency_replaced:return module(image,feature,history,self.audit_mode)
        output = module(image,feature)
        seed = self.state_seeds[index-1]
        # Match the joint arm's state source: current feature BEFORE Fre,
        # rather than introduce a pre/post-Fre readout confound in ablation.
        return output,seed['state_update'](seed['norm'](feature),history,self.audit_mode)

    def _decoder(self,stage,feature,state):
        if not self.decoder_replaced:return self._stage(stage,feature),state
        for block in stage:
            if self.training and torch.is_grad_enabled():
                feature,state = checkpoint(block,feature,state,self.audit_mode,use_reentrant=False)
            else:feature,state = block(feature,state,self.audit_mode)
        return feature,state

    def _align(self,state,index,feature):
        return self.state_transitions[index](F.interpolate(state,feature.shape[-2:],mode='bilinear',align_corners=False))

    def forward(self,image,noise_emb=None,return_states=False):
        e1 = self._stage(self.encoder_level1,self.patch_embed(image))
        e2 = self._stage(self.encoder_level2,self.down1_2(e1))
        e3 = self._stage(self.encoder_level3,self.down2_3(e2))
        latent = self._stage(self.latent,self.down3_4(e3))
        latent,state = self._frequency(1,image,latent,None); states = {'fre1':state}
        feature = self.reduce_chan_level3(torch.cat((self.up4_3(latent),e3),1))
        feature,state = self._decoder(self.decoder_level3,feature,self._align(state,0,feature))
        feature,state = self._frequency(2,image,feature,state); states['fre2'] = state
        feature = self.reduce_chan_level2(torch.cat((self.up3_2(feature),e2),1))
        feature,state = self._decoder(self.decoder_level2,feature,self._align(state,1,feature))
        feature,state = self._frequency(3,image,feature,state); states['fre3'] = state
        feature = torch.cat((self.up2_1(feature),e1),1)
        feature,state = self._decoder(self.decoder_level1,feature,self._align(state,2,feature))
        if self.decoder_replaced:states['decoder1'] = state
        prediction = self.output(self._stage(self.refinement,feature))+image
        return (prediction,states) if return_states else prediction

    def matching_loss(self,states,target):
        losses = [F.l1_loss(self.state_heads[name](state).float().tanh(),
            structure_descriptor(target,state.shape[-2:])) for name,state in states.items()]
        return torch.stack(losses).mean()

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            higher_lr=sum(p.numel() for n,p in self.named_parameters() if p.requires_grad and self.is_adapter_parameter(n)),
            replaced_fre=3 if self.frequency_replaced else 0,
            replaced_decoder_blocks=sum(len(getattr(self,n)) for n in
                ('decoder_level3','decoder_level2','decoder_level1')) if self.decoder_replaced else 0)
