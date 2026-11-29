from pathlib import Path
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[2]
BANK_PATH=ROOT/'third_party/qurec_reference/degradation_text_bank.pt'
TEXTS=('Noise','Rain','Haze','Blur','Lowlight')


def load_bank(path=BANK_PATH):
    if not Path(path).is_file():
        raise RuntimeError('Prepare frozen CLIP prototypes first: python -m experiments.qurec_main.prepare_prototypes')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    bank=payload.get('embeddings')
    if (payload.get('encoder')!='OpenAI CLIP ViT-B/32' or tuple(payload.get('texts',()))!=TEXTS
            or not torch.is_tensor(bank) or bank.shape!=(5,512) or not torch.isfinite(bank).all()
            or not torch.allclose(bank.float().norm(dim=-1),torch.ones(5),atol=1e-5)):
        raise RuntimeError('Invalid CLIP degradation prototype bank')
    return bank.float()


def auxiliary_losses(probabilities,task_ids):
    """Image-level weak semantic supervision, not clean token-level labels."""
    if probabilities.ndim!=3 or probabilities.shape[-1]!=5:raise ValueError(probabilities.shape)
    mapping=task_ids.new_tensor([0,0,0,1,2,3,4])
    labels=mapping[task_ids]
    mean=probabilities.float().mean(1)
    matching=F.nll_loss(mean.clamp_min(1e-8).log(),labels)
    soft=mean.mean(0)
    hard=F.one_hot(probabilities.argmax(-1),5).float()
    straight=hard-probabilities.detach()+probabilities
    usage=straight.mean((0,1))
    balancing=.7*(5*soft.square().sum()-1)+.3*(5*usage.square().sum()-1)
    accuracy=(mean.argmax(-1)==labels).float().mean()
    return matching,balancing,accuracy
