"""Use the standard evaluation CLI with the isolated soft-TKSA model registered."""

from .runtime import register,source_digest


def main():
    import torch
    import evaluate_experiment as shared
    from utils import evaluation_progress
    register()
    args=shared.build_parser().parse_args()
    if not args.identity_baseline:
        cp=torch.load(args.ckpt,map_location='cpu',weights_only=False,mmap=True)
        if float(cp['state_dict']['net.decoder_level1.2.attn.sparse_progress'])!=1.:
            raise RuntimeError('Expected fully enabled TKSA')
    previous=evaluation_progress.evaluation_protocol
    def protocol(args,variant):
        result=previous(args,variant)
        result['soft_tksa_source_sha256']=source_digest()
        return result
    shared.evaluation_protocol=protocol
    shared.main()


if __name__=='__main__':main()
