"""One real optimizer update on the core; no dummy policy or success output.

The caller supplies a frozen pretrained vision/language backbone, a TRAINING
batch and optimizer. Full dataset ingestion and pretrained integration are
separate, pending GPU work. Frozen LLM weights MUST NOT imply no_grad forward:
the prefix projector needs gradients through the frozen language model.
"""
import torch
from .models.region_loss import v10_loss


def freeze_backbones(core):
    for module in (core.mvsm.vision_encoder, core.language_model):
        module.requires_grad_(False)
        module.eval()


def train_step(core, optimizer, batch, config):
    core.train()
    core.mvsm.vision_encoder.eval()
    core.language_model.eval()
    optimizer.zero_grad(set_to_none=True)
    output = core(batch['images'], batch['proposals'], batch['text_tokens'], batch['text_mask'])
    losses = v10_loss(output, batch['actions'], batch.get('positive_mask'),
        rho=config['rho'], lambda_align=config['lambda_align'], lambda_gate=config['lambda_gate'])
    if not torch.isfinite(losses['total']):
        raise FloatingPointError('Nonfinite training loss')
    losses['total'].backward()
    trainable = [p for p in core.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, config.get('max_grad_norm',1.), error_if_nonfinite=True)
    optimizer.step()
    return {k:float(v.detach()) if isinstance(v,torch.Tensor) else v for k,v in losses.items()} | {'grad_norm':float(norm)}
