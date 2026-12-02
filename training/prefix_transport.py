"""Differentiate the actual prefix while retaining a common donor working state."""
from dataclasses import replace
import torch
from embedded_experts import ExpertState
from isolated_writer import replay_bank
from train_role_readout import value_logp


def physical_endpoint(parent, delta, fraction=1.):
    """One final cast from the physical FP64 displacement of stored tensors."""
    return (parent.double()+float(fraction)*delta.double()).to(parent.dtype)


def prefix_graph(block, prepared):
    """State-only native recurrence, with no discarded prefix output graph.

    Frozen Qwen features are inputs. Every bank/working transition keeps its
    parameter graph. Only non-writing bank identities are skipped (batch one).
    """
    cut = prepared['cut']
    raw, source, mask = prepared['raw'], prepared['source'], prepared['mask']
    if raw.shape[0] != 1 or block.config.format_version < 2 or cut < 1:
        raise ValueError('Expected a nonempty isolated batch-one prefix')
    state = block.initial_state(1)
    bank, working = state.user, state.working
    for pos in range(cut):
        x = raw[:, pos].detach().to(block.source.dtype)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        if bool(mask[0, pos]):
            u = source[:, pos].detach().to(block.source.dtype)
            u = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6)
            fresh = torch.tanh(torch.einsum('bd,edr->ber', u, block.source))
            features = torch.cat((u[:, None].expand(-1, block.config.experts, -1),
                                  bank, fresh, fresh-bank), dim=-1)
            retain = torch.sigmoid((features*block.retain).sum(-1)+block.retain_bias)
            write = torch.sigmoid((features*block.write).sum(-1)+block.write_bias)
            bank = torch.tanh(retain[..., None]*bank+write[..., None]*fresh)
        working = torch.tanh(torch.einsum('bd,edr->ber', x, block.input)
            + torch.einsum('ber,ers->bes', bank, block.memory_read)
            + torch.tanh(block.recurrence)*working)
    return ExpertState(bank, working, cut)


def source_states(model, item, *, detached_working=False):
    state = prefix_graph(model.experts, item['alternatives'][0])
    if detached_working:
        state = replace(state, working=state.working.detach())
    p = item['donor_prepared']
    donor = replay_bank(model.experts, p['source'][:, :p['cut']], p['mask'][:, :p['cut']])
    return state, replace(state, user=donor)


def full_margins(model, item, head32, *, detached_working=False, precision='add32', states=None):
    states = source_states(model, item, detached_working=detached_working) if states is None else states
    a, b = item['alternatives']
    return torch.stack([value_logp(model,a,s,precision=precision,head32=head32).sum()
        - value_logp(model,b,s,precision=precision,head32=head32).sum() for s in states])


def bounded_direction(jacobian, margins, scales, ridge, radius=8.):
    """Ridge least squares in block-normalized coordinates; TRAIN only.

    Fit wrong signed sides to +.25, preserve correct sides, and require source
    contrast to clear the original absolute centre. The actual native gate is
    applied later; this function returns a linear proposal and its diagnostics.
    """
    if jacobian.ndim != 2 or margins.shape != (jacobian.shape[0]//2, 2):
        raise ValueError('Expected interleaved own/donor rows')
    if scales.shape != (jacobian.shape[1],) or not (scales > 0).all() or ridge <= 0 or radius <= 0:
        raise ValueError('Positive scales, ridge and radius required')
    j = jacobian.double()*scales.double()[None]
    m = margins.double()
    signs = m.new_tensor([1., -1.]).repeat(m.shape[0])
    signed = m.flatten()*signs
    weights = torch.where(signed > 0, 4., 1.)
    a = j*signs[:,None]*weights[:,None]
    b = torch.where(signed > 0, 0., .25-signed)*weights
    contrast = (j[::2]-j[1::2])/2
    centre, d = (m[:,0]+m[:,1])/2, (m[:,0]-m[:,1])/2
    a = torch.cat((a,contrast))
    b = torch.cat((b,(centre.abs()+.25-d).clamp(min=0)))
    gram = a@a.T
    alpha = torch.linalg.solve(gram+ridge*torch.eye(len(b),dtype=a.dtype,device=a.device),b)
    u = a.T@alpha
    before = u.norm()
    u = u*torch.clamp(radius/before.clamp(min=1e-30),max=1.)
    delta = (u*scales).to(jacobian.dtype)
    predicted = m+(jacobian.double()@delta.double()).reshape_as(m)
    return delta, dict(ridge=ridge,unbounded_norm=float(before),normalized_norm=float(u.norm()),
        linear_residual=float((a@u-b).norm()),predicted=predicted.tolist())
