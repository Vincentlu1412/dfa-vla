"""Same-GPU SAM measurements. Single-prompt timing is NOT proposal generation."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from dfavla.core import file_hash, write_json
from dfavla.diagnostics import measure_callable


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend',choices=['mobile','vit_h'],required=True)
    p.add_argument('--checkpoint',required=True); p.add_argument('--image',required=True)
    p.add_argument('--out',required=True); p.add_argument('--repeats',type=int,default=50)
    p.add_argument('--warmup',type=int,default=10); p.add_argument('--points-per-side',type=int,default=16)
    p.add_argument('--points-per-batch',type=int,default=64)
    a=p.parse_args()
    if Path(a.out).exists(): raise FileExistsError(a.out)
    if not torch.cuda.is_available(): raise RuntimeError('This benchmark requires a CUDA GPU')
    if a.backend=='mobile':
        from mobile_sam import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
        key='vit_t'
    else:
        from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
        key='vit_h'
    rgb=np.asarray(Image.open(a.image).convert('RGB'))
    model=sam_model_registry[key](checkpoint=a.checkpoint).to('cuda').eval()
    predictor=SamPredictor(model)
    generator=SamAutomaticMaskGenerator(model,points_per_side=a.points_per_side,
        points_per_batch=a.points_per_batch,crop_n_layers=0)
    kw=dict(warmup=a.warmup,repeats=a.repeats,synchronize=torch.cuda.synchronize)
    counts=[]
    def generate():
        masks=generator.generate(rgb); counts.append(len(masks)); return masks
    with torch.inference_mode():
        # Full public set_image path includes resize, transfer, preprocessing and encoder.
        encoder=measure_callable(lambda:predictor.set_image(rgb),**kw)
        predictor.set_image(rgb)
        point=np.array([[rgb.shape[1]/2,rgb.shape[0]/2]],dtype=np.float32)
        decoder=measure_callable(lambda:predictor.predict(point_coords=point,
            point_labels=np.ones(1,dtype=np.int32),multimask_output=True),**kw)
        amg=measure_callable(generate,**kw)
    write_json(a.out,dict(backend=a.backend,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
        cuda=torch.version.cuda,dtype='float32',image_shape=list(rgb.shape),image_sha256=file_hash(a.image),
        checkpoint_sha256=file_hash(a.checkpoint),points_per_side=a.points_per_side,
        points_per_batch=a.points_per_batch,crop_n_layers=0,
        encoder_with_preprocessing=encoder,cached_single_prompt_decoder_with_postprocessing=decoder,
        automatic_mask_generation=amg,proposal_counts=counts[-a.repeats:],
        note='Measured public API scopes; encoder+cached decoder does not equal AMG or DFA-VLA pipeline'))

if __name__=='__main__': main()
