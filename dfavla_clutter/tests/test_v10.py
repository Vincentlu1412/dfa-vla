import pytest
import torch
from torch import nn
from types import SimpleNamespace
from dfavla.models.dfaf import DFAF
from dfavla.models.mvsm import MVSM, ProposalBatch
from dfavla.models.policy import DFAVLACore
from dfavla.models.region_loss import region_alignment, action_head
from dfavla.diagnostics import target_attention_mass, parameter_audit
from dfavla.training import freeze_backbones, train_step


def test_positive_negative_ranking_and_spatial_order():
    v=torch.tensor([[[1.,0.],[0.,1.],[-1.,0.]]]); t=v[:,:1]
    assert DFAF(2,2)(v,t).selected_indices.tolist()==[[0,1]]
    assert DFAF(2,None)(v,t).selected_indices.tolist()==[[0,1,2]]


def test_region_positive_beats_negative_and_masks_work():
    v=torch.tensor([[[1.,0.],[-1.,0.],[0.,1.]]],requires_grad=True)
    t=torch.tensor([[1.,0.]])
    good,_=region_alignment(v,t,torch.tensor([[1,0,0]]))
    bad,_=region_alignment(v,t,torch.tensor([[0,1,0]]))
    assert good < bad
    bad.backward(); assert torch.isfinite(v.grad).all()
    loss, skipped=region_alignment(v,t,torch.zeros(1,3,dtype=torch.bool))
    assert loss.item()==0 and skipped==1
    with pytest.raises(ValueError):
        region_alignment(v,t,torch.tensor([[1,0,0]]),torch.tensor([[0,1,1]]))


def test_attention_pruning_cannot_hide_absolute_mass_drop():
    a=target_attention_mass([[.2,.3,.5]], [.5,0], [0,1])
    b=target_attention_mass([[.1,.9]], [1], [0])
    assert a['target_mass_absolute']==b['target_mass_absolute']==.1
    assert a['target_mass_given_visual']==.2
    assert b['target_mass_given_visual']==1
    with pytest.raises(ValueError): target_attention_mass([[.3,.4]], [1], [0])


class Vision(nn.Module):
    def __init__(self):
        super().__init__(); self.conv=nn.Conv2d(3,8,4,4)
    def forward(self,x): return self.conv(x).flatten(2).transpose(1,2)


class CausalBackbone(nn.Module):
    def __init__(self):
        super().__init__(); self.layer=nn.Linear(12,12)
    def forward(self,inputs_embeds,attention_mask,return_dict):
        # Differentiable causal context: final text actually depends on vision.
        x=inputs_embeds*attention_mask[...,None]
        return SimpleNamespace(last_hidden_state=self.layer(x.cumsum(1)))


def fixture():
    core=DFAVLACore(MVSM(Vision(),8,12,crop_size=16),DFAF(12,2),CausalBackbone(),action_head(12))
    batch={'images':torch.rand(2,3,16,16),
        'proposals':ProposalBatch(torch.tensor([[[0.,0.,.5,.5],[.5,.5,1.,1.]]]*2),
            torch.ones(2,2,16,16),torch.ones(2,2,dtype=torch.bool)),
        'text_tokens':torch.rand(2,4,12),'text_mask':torch.tensor([[0,0,1,1],[1,1,1,0]]),
        'actions':torch.rand(2,7)*2-1,'positive_mask':torch.tensor([[1,0],[0,1]])}
    return core,batch


def test_frozen_backbone_transmits_prefix_gradients_and_updates():
    torch.manual_seed(3)
    core,batch=fixture(); freeze_backbones(core)
    old=core.mvsm.projection.weight.detach().clone()
    opt=torch.optim.AdamW([p for p in core.parameters() if p.requires_grad],lr=1e-3)
    # Crucially, action loss ALONE must reach the prefix, no alignment shortcut.
    log=train_step(core,opt,batch,dict(rho=.5,lambda_align=0,lambda_gate=0))
    assert log['grad_norm']>0
    assert not torch.equal(old,core.mvsm.projection.weight)
    assert all(p.grad is None for p in core.language_model.parameters())
    assert core.mvsm.position_projection.weight.grad is not None


def test_left_and_right_padding_select_same_last_real_text():
    core,batch=fixture(); core.eval()
    t=torch.rand(1,2,12); pad=torch.zeros(1,2,12)
    img=batch['images'][:1]; p=batch['proposals']
    p=ProposalBatch(p.boxes[:1],p.masks[:1],p.valid[:1])
    a=core(img,p,torch.cat((pad,t),1),torch.tensor([[0,0,1,1]])).actions
    b=core(img,p,torch.cat((t,pad),1),torch.tensor([[1,1,0,0]])).actions
    assert torch.allclose(a,b,atol=1e-6)


def test_empty_proposals_fall_back_to_global_tokens():
    core,batch=fixture(); p=ProposalBatch(torch.empty(2,0,4),torch.empty(2,0,16,16),torch.empty(2,0,dtype=torch.bool))
    out=core(batch['images'],p,batch['text_tokens'],batch['text_mask'])
    assert out.mvsm.local_tokens.shape==(2,0,8)
    assert out.actions.shape==(2,7)


def test_exact_new_parameter_budget_excludes_pretrained_weights():
    modules=nn.ModuleDict({'projection':nn.Linear(1024,4096), 'position':nn.Linear(4,4096,bias=False),
        'dfaf':DFAF(4096), 'action':action_head()})
    assert parameter_audit(modules)['trainable']==5273607


def test_v11_qv_lora_and_sparse_adapter_parameter_budget():
    from dfavla.diagnostics import expected_qv_lora_parameters
    lora = expected_qv_lora_parameters(hidden_size=4096, layers=32, rank=8)
    sparse = 4 * 4096 + 2 * 4096 + 1
    assert lora == 4194304
    assert lora + sparse == 4218881


def test_mask_proposals_keep_location_and_never_use_empty_masks():
    import numpy as np
    from dfavla.segmentation import proposals_from_masks
    mask=np.zeros((10,10),bool);mask[2:6,3:8]=True
    p=proposals_from_masks([{'segmentation':mask},{'segmentation':np.zeros_like(mask)}],(10,10))
    assert p.boxes.shape==(1,1,4)
    assert torch.allclose(p.boxes[0,0],torch.tensor([3/9,2/9,7/9,5/9]))
    assert p.valid.all()


def test_all_four_suite_horizons_and_clutter_scope():
    from dfavla.core import read_json,validate_config
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    for suite in ['libero_spatial','libero_object','libero_goal','libero_10']:
        c=read_json(root/f'configs/{suite}_smoke.json');validate_config(c)
        c['max_steps']=1
        with pytest.raises(ValueError): validate_config(c)
    c=read_json(root/'configs/libero_goal_smoke.json');c['levels']=[0,3,5,8]
    with pytest.raises(ValueError): validate_config(c)


def test_no_gate_ablation_reports_no_trainable_gate_weights():
    m=DFAF(8,2,gate_mode='ones')
    out=m(torch.randn(1,4,8),torch.randn(1,2,8))
    assert torch.equal(out.gates,torch.ones_like(out.gates))
    assert parameter_audit(m)['trainable']==0


def test_alignment_cannot_silently_train_without_target_annotations():
    from dfavla.models.region_loss import v10_loss
    core,batch=fixture()
    out=core(batch['images'],batch['proposals'],batch['text_tokens'],batch['text_mask'])
    with pytest.raises(ValueError,match='TRAINING target annotations'):
        v10_loss(out,batch['actions'],None,rho=.5)
