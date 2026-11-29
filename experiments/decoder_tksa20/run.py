"""Offline complete Decoder+Refinement replacement:20 TKSA blocks."""
from pathlib import Path
import torch
from experiments.multiscale_tksa import run as parent
from utils.evaluation_progress import protocol_digest
from .runtime import VARIANTS,source_digest

_parser=parent.parser
_configuration=parent.configuration
_command=parent.command
_status=parent.checkpoint_status
_evaluation_commands=parent.evaluation_commands


def parser():
    p=_parser()
    p.set_defaults(tag='decoder-tksa20-s25-m4-offline-v1',sparse_updates=1536)
    return p


def configuration(args):
    cfg=_configuration(args)
    cfg.update(architecture='all20 Decoder+Refinement attention blocks use TKSA:6+6+4+4',
        decoder_tksa20_version=1,attention_blocks=20,new_sparse_blocks=19,
        replacement_stages=['decoder_level3','decoder_level2','decoder_level1','refinement'],
        preserved='trained soft bands, existing TKSA, QKV/depthwise/temperature/projection/GDFN/residual weights; Encoder+Latent attention stay MDTA')
    cfg['study_fingerprint']=protocol_digest({k:v for k,v in cfg.items() if k!='study_fingerprint'})
    return cfg


def command(cfg,path,resume=None):
    result=_command(cfg,path,resume);result[3]='experiments.decoder_tksa20.train';return result


def checkpoint_status(cfg,directory):
    directory=Path(directory)
    for path in [directory/'last.ckpt',*directory.glob('best-balanced-*.ckpt')]:
        if not path.is_file():continue
        cp=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        if cp['hyper_parameters'].get('decoder_tksa20_version')!=1 or int(cp['state_dict'].get('net._decoder_tksa20_version',0))!=1:
            raise RuntimeError('Cannot resume a16-layer/other checkpoint as20-layer')
        expected={f'net.{stage}.{i}.attn.sparse_progress' for stage,n in [('decoder_level3',6),('decoder_level2',6),('decoder_level1',4),('refinement',4)] for i in range(n)}
        actual={k for k in cp['state_dict'] if k.endswith('.attn.sparse_progress')}
        if actual!=expected:raise RuntimeError('Expected exactly20 Decoder/Refinement TKSA progress buffers')
        progress=float(cp['state_dict']['net._multiscale_progress'])
        for key in expected:
            value=1. if key=='net.decoder_level1.2.attn.sparse_progress' else progress
            if abs(float(cp['state_dict'][key])-value)>1e-6:raise RuntimeError('Layer progress disagrees with global migration')
    return _status(cfg,directory)


def evaluation_commands(args,cfg,output):
    commands=_evaluation_commands(args,cfg,output)
    for cmd in commands:cmd[3]='experiments.decoder_tksa20.evaluate'
    return commands


def main():
    from experiments.multiscale_tksa import preflight as parent_preflight
    from .preflight import run as preflight
    bindings=dict(parser=parser,configuration=configuration,command=command,checkpoint_status=checkpoint_status,
        evaluation_commands=evaluation_commands,VARIANTS=VARIANTS,source_digest=source_digest)
    previous={key:getattr(parent,key) for key in bindings};old_preflight=parent_preflight.run
    try:
        for key,value in bindings.items():setattr(parent,key,value)
        parent_preflight.run=preflight
        parent.main()
    finally:
        parent_preflight.run=old_preflight
        for key,value in previous.items():setattr(parent,key,value)


if __name__=='__main__':main()
