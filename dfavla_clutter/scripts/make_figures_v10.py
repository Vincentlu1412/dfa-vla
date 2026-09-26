from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT=Path(__file__).resolve().parents[1]/'figures'; OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
ink='#203248'; blue='#e8f0fa'; green='#e7f3ef'; gold='#fff2d7'; edge='#6d8194'
def setup():
    f,a=plt.subplots(figsize=(12,6.0)); f.subplots_adjust(left=.015,right=.985,top=.98,bottom=.025)
    a.set_xlim(0,12);a.set_ylim(0,6);a.axis('off');return f,a
def box(a,x,y,w,h,title,body,color=blue):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=.09',facecolor=color,edgecolor=edge,lw=1.3))
    a.text(x+w/2,y+h-.24,title,ha='center',va='top',size=15,weight='bold',color=ink)
    a.text(x+w/2,y+h/2-.15,body,ha='center',va='center',size=13,color=ink,linespacing=1.4)
def arrow(a,start,end,color=ink):
    a.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=15,lw=1.5,color=color))
def save(f,name):
    for ext in ['svg','pdf','png']: f.savefig(OUT/f'{name}.{ext}',dpi=300,facecolor='white')
    plt.close(f)

f,a=setup()
a.text(.1,5.75,'MVSM   |   Global context and mask guided local features',size=20,weight='bold',color=ink)
box(a,.15,2.35,1.65,1.3,'RGB frame','224 x 224\npolicy view')
box(a,2.2,3.6,2.3,1.6,'Shared DINOv2','ViT-L/14   frozen\n16 x 16 patches',green)
box(a,5.05,3.6,2.65,1.6,'Global tokens','256 x 1024\npatch xyxy coordinates',green)
box(a,2.2,.65,2.3,1.85,'MobileSAM','frozen automatic\nmask generation\nM <= 16 proposals',green)
box(a,5.05,.65,2.65,1.85,'Local tokens','mask / crop / resize\nshared DINOv2\nmean pool each crop',green)
box(a,8.25,2.25,3.45,2.35,'Project and locate','concatenate 256 + M tokens\nlinear 1024 -> 4096\n+ linear xyxy -> 4096\ntrainable projection + position',gold)
arrow(a,(1.8,3.2),(2.2,4.25));arrow(a,(1.8,2.6),(2.2,1.65))
arrow(a,(4.5,4.35),(5.05,4.35));arrow(a,(4.5,1.55),(5.05,1.55))
arrow(a,(7.7,4.3),(8.25,3.8));arrow(a,(7.7,1.6),(8.25,2.7))
a.text(9.95,1.45,'V: (256 + M) x 4096\nto the DFAF prefix filter',ha='center',size=14,color=ink)
arrow(a,(9.95,2.25),(9.95,1.98))
a.text(.15,.15,'No detected masks: use global tokens only.  M counts proposals; K counts retained tokens.',size=12,color=edge)
save(f,'figure1_mvsm_v10')

f,a=setup()
a.text(.1,5.75,'DFAF   |   Filter once before the causal language backbone',size=20,weight='bold',color=ink)
box(a,.15,3.3,2.35,1.55,'Visual candidates','V from MVSM\nN = 256 + M')
box(a,3.0,3.3,2.5,1.55,'Score and select','signed cosine(V, t)\nTop-K, default K = 5\nrestore candidate order')
box(a,6.05,3.3,2.45,1.55,'Scalar gating','alpha = sigmoid(\nVselected wv + t wt)\nF = alpha * Vselected',gold)
box(a,9.1,3.3,2.65,1.55,'Visual prefix','[F ; full text tokens]\nK + L positions')
box(a,.15,.65,2.35,1.65,'Instruction tokens','frozen input embeddings\nfull sequence T\nmasked mean t',green)
box(a,6.05,.65,2.45,1.65,'LLaMA 2 7B','frozen weights\ncausal self attention\nlast valid text state',green)
box(a,9.1,.65,2.65,1.65,'Continuous action','trainable MLP\n4096 -> 256 -> 7\ntanh + OSC convention',gold)
for x1,x2 in [(2.5,3),(5.5,6.05),(8.5,9.1)]:arrow(a,(x1,4.08),(x2,4.08))
arrow(a,(2.5,1.85),(3.8,3.3));a.text(2.7,2.55,'t',size=15,color=ink)
arrow(a,(2.5,1.45),(6.05,3.3));a.text(4.4,2.42,'t',size=15,color=ink)
arrow(a,(10.45,3.3),(7.25,2.3));arrow(a,(8.5,1.48),(9.1,1.48))
a.plot([1.32,1.32,11.9,11.9,11.75],[.65,.35,.35,3.85,3.85],color='#b28736',lw=1.4)
arrow(a,(11.9,3.85),(11.75,3.85),color='#b28736')
a.text(3.9,.44,'Full instruction tokens are preserved',size=11,color='#987021',ha='center')
a.text(.15,.04,'Base v10 has no LoRA.  Dense, absolute-cosine and no-gate settings are separate ablations.',size=11,color=edge)
save(f,'figure2_dfaf_v10')

