"""Keep weak prototype supervision subordinate to restoration gradients."""
import torch


def bounded_router_auxiliary(reconstruction,weighted_auxiliary,replacement,fraction=.1):
    """Auxiliary gradients update the matcher only, capped against new-core L1.

    The restored-image loss still backpropagates normally through every path.
    This intentionally differs from QuReC's unconstrained auxiliary backward.
    """
    parameters=[p for p in replacement.parameters() if p.requires_grad]
    router=[p for name,p in replacement.named_parameters()
            if name.startswith(('router_proj.','routing_logit_scale')) and p.requires_grad]
    main=torch.autograd.grad(reconstruction,parameters,retain_graph=True,allow_unused=True)
    auxiliary=torch.autograd.grad(weighted_auxiliary,router,retain_graph=True,allow_unused=True)
    norm=lambda gradients:torch.stack([g.detach().float().square().sum() for g in gradients if g is not None]).sum().sqrt()
    main_norm,aux_norm=norm(main),norm(auxiliary)
    scale=(fraction*main_norm/(aux_norm+1e-12)).clamp(max=1.).detach()
    injection=sum(((p-p.detach())*g.detach()*scale).sum() for p,g in zip(router,auxiliary) if g is not None)
    loss=reconstruction+weighted_auxiliary.detach()+injection
    return loss,dict(auxiliary_gradient_scale=scale,reconstruction_gradient_norm=main_norm,
                     auxiliary_gradient_requested_norm=aux_norm,auxiliary_gradient_applied_norm=scale*aux_norm)
