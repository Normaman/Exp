import torch
import torch.nn.functional as F
from .operators import clean_relations,windows


def aligned_pair(metadata):
    if len(metadata)<3 or len(metadata[1])!=2:return False
    pair=metadata[2]
    return int(pair[0])>=0 and int(pair[0])==int(pair[1]) and sorted(int(x) for x in metadata[1])==[1,3]


def relation_alignment(net,features,clean):
    """Shadow structure-head pass: auxiliary gradient never enters the backbone.

    The same head also generates the live restoration attention in the main
    forward. This is not a disconnected auxiliary classifier or frozen router.
    """
    losses=[]
    for name,feature in features.items():
        module=net.get_submodule(name)
        log_prob=module.relations(feature.detach())
        target=clean_relations(clean,feature.shape[-2:])[:,None]
        error=F.kl_div(log_prob.float(),target,reduction='none').sum(-1).mean(1)
        valid=windows(feature.new_ones(feature.shape[0],1,*feature.shape[-2:]))[:,:,0].float()
        losses.append((error*valid).sum()/valid.sum().clamp_min(1))
    if not losses:raise ValueError('Missing live encoder matching features')
    return torch.stack(losses).mean().clamp_min(0.)


def bounded_auxiliary_weight(reconstruction,auxiliary,peak,ramp):
    # Limit the scalar auxiliary loss to 5% of reconstruction loss. This is NOT
    # a bound on gradient norms. Gradients are restricted to structure heads.
    return torch.minimum(reconstruction.detach().new_tensor(peak*ramp),
                         .05*reconstruction.detach()/auxiliary.detach().clamp_min(1e-8))
