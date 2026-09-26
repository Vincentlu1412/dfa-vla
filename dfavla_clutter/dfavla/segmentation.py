"""Deterministic adapter from an official SAM AMG to one frame's MVSM proposals."""
import numpy as np
import torch
from .models.mvsm import ProposalBatch


def proposals_from_masks(records, image_shape, max_proposals=16, device='cpu'):
    if max_proposals < 0:
        raise ValueError('max_proposals must be nonnegative')
    h,w=image_shape[:2]
    if min(h,w)<2: raise ValueError('Image too small')
    valid=[]
    for r in records:
        m=np.asarray(r['segmentation'],dtype=bool)
        if m.shape!=(h,w): raise ValueError('Mask coordinate system differs from policy image')
        yy,xx=np.where(m)
        if len(xx)==0: continue
        x1,x2=int(xx.min()),int(xx.max()); y1,y2=int(yy.min()),int(yy.max())
        if x2<=x1 or y2<=y1: continue
        box=[x1/(w-1),y1/(h-1),x2/(w-1),y2/(h-1)]
        valid.append((float(r.get('predicted_iou',0)),float(r.get('stability_score',0)),box,m))
    valid.sort(key=lambda v:(-v[0],-v[1],*v[2]))
    valid=sorted(valid[:max_proposals],key=lambda v:tuple(v[2]))
    boxes=torch.tensor([v[2] for v in valid],dtype=torch.float32,device=device).reshape(1,-1,4)
    masks=torch.tensor(np.stack([v[3] for v in valid]) if valid else np.zeros((0,h,w)),device=device).unsqueeze(0)
    return ProposalBatch(boxes,masks,torch.ones((1,len(valid)),dtype=torch.bool,device=device))
