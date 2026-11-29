"""Calibrate each L2/L1/refinement block update, NOT an output image head.

Retain the AFEM source encoder/Fre/decoder parameters. No pure replacement
claim: old blocks propose updates; local/spectral operators CHANGE updates.
Four arms separate local-vs-window-spectral processing and FFT supervision.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from experiments.bottleneck_afem.model import AdaIR as Source
from .operators import ObservationReference, UpdateCalibration, AUDITS

ARMS = ('local_l1','local_fft','spectral_l1','spectral_fft')
PREFIX, VERSION = 'structure_recovery_', 1
STAGES = ('decoder_level2','decoder_level1','refinement')


class AdaIR(Source):
    def __init__(self,*args,configuration=PREFIX+'spectral_fft',source_state=None,width=24,**kwargs):
        arm = configuration.removeprefix(PREFIX)
        if arm not in ARMS or width < 4: raise ValueError('Known arm and width>=4 required')
        super().__init__(*args,configuration='bottleneck_afem_rfem_afem',**kwargs)
        self.recovery_arm = arm
        dim = self.patch_embed.proj.out_channels
        with torch.random.fork_rng(devices=[]):
            self.references = nn.ModuleDict({name:ObservationReference(ch,width)
                for name,ch in (('coarse',2*dim),('fine',dim))})
            self.update_calibrators = nn.ModuleDict({stage:nn.ModuleList([
                UpdateCalibration(2*dim,width,arm.split('_')[0]) for _ in getattr(self,stage)]) for stage in STAGES})
        self.register_buffer('_structure_recovery_version',torch.tensor(VERSION))
        self.register_buffer('_structure_recovery_arm',torch.tensor(ARMS.index(arm)))
        if source_state is not None:self.load_source(source_state)

    @staticmethod
    def is_recovery_parameter(name):return name.startswith(('references.','update_calibrators.'))

    @staticmethod
    def is_added_state(name):return AdaIR.is_recovery_parameter(name) or name.startswith('_structure_recovery_')

    def is_adapter_parameter(self,name):return self.is_recovery_parameter(name) or super().is_adapter_parameter(name)

    def load_source(self,state):
        expected={k for k in self.state_dict() if not self.is_added_state(k)}
        if set(state)!=expected or int(state.get('_bottleneck_afem_arm',-1))!=0:
            raise RuntimeError('Complete native RFEM+AFEM source required; no output-head/source mixing')
        merged=dict(self.state_dict());merged.update(state)
        nn.Module.load_state_dict(self,merged,strict=True)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if (int(state_dict.get('_structure_recovery_version',-1))!=VERSION or
            int(state_dict.get('_structure_recovery_arm',-1))!=ARMS.index(self.recovery_arm)):
            raise RuntimeError('Wrong recovery arm/version; use load_source for AFEM initialization')
        return nn.Module.load_state_dict(self,state_dict,strict=strict,assign=assign)

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        if '_structure_recovery_arm' in self._buffers and (
            int(state.get(prefix+'_structure_recovery_version',-1))!=VERSION or
            int(state.get(prefix+'_structure_recovery_arm',-1))!=ARMS.index(self.recovery_arm)):
            raise RuntimeError('Recursive recovery arm/version mismatch')
        super()._load_from_state_dict(state,prefix,*args,**kwargs)

    @property
    def migration_complete(self):return True

    def set_recovery_audit(self,mode):
        if mode not in AUDITS:raise ValueError(mode)
        for stage in self.update_calibrators.values():
            for layer in stage:layer.audit_mode=mode

    def collect_recovery_diagnostics(self,enabled):
        for stage in self.update_calibrators.values():
            for layer in stage:layer.collect_diagnostics=enabled

    def recovery_diagnostics(self):
        rows=[layer.last_diagnostics for stage in self.update_calibrators.values()
              for layer in stage if layer.last_diagnostics]
        return {key:torch.stack([row[key] for row in rows]).mean() for key in rows[0]} if rows else {}

    def _recover(self,name,value,reference):
        for block,calibrator in zip(getattr(self,name),self.update_calibrators[name]):
            native=self._stage((block,),value)
            # Recompute only the added operator during training to bound
            # activation memory; old block checkpointing remains untouched.
            value=(checkpoint(calibrator,value,native,reference,use_reentrant=False)
                   if self.training and torch.is_grad_enabled() else calibrator(value,native,reference))
        return value

    def forward(self,image,noise_emb=None):
        e1=self._stage(self.encoder_level1,self.patch_embed(image))
        e2=self._stage(self.encoder_level2,self.down1_2(e1))
        e3=self._stage(self.encoder_level3,self.down2_3(e2))
        coarse,fine=self.references['coarse'](image,e2),self.references['fine'](image,e1)
        latent=self.fre1(image,self.bottleneck_enhancer(self._stage(self.latent,self.down3_4(e3))))
        d3=self._stage(self.decoder_level3,self.reduce_chan_level3(torch.cat((self.up4_3(latent),e3),1)))
        d3=self.fre2(image,d3)
        d2=self._recover('decoder_level2',self.reduce_chan_level2(torch.cat((self.up3_2(d3),e2),1)),coarse)
        d2=self.fre3(image,d2)
        d1=self._recover('decoder_level1',torch.cat((self.up2_1(d2),e1),1),fine)
        return self.output(self._recover('refinement',d1,fine))+image

    def parameter_summary(self):
        return dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
            added=sum(p.numel() for n,p in self.named_parameters() if self.is_recovery_parameter(n)),
            calibrated_blocks={stage:len(modules) for stage,modules in self.update_calibrators.items()},
            exact_source_initialization=True,no_GT_or_task_at_inference=True,
            retained='All AFEM26 encoder/Fre/soft-band/TKSA/bottleneck/decoder parameters; no output detail head',
            note='Added local/spectral update calibration, not pure StarIR or a pure module replacement')
