"""Audit the completed small-subset diagnostic summaries without claiming rollout performance."""
import csv, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence/rebuttal-diagnostics'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=E/'subset/manifest.json'
reference=None; rows=[]; unverified=set()
for name in ['dfa5','dfa32','forced5']:
 folder=E/'runs'/name; summary=read(folder/'summary.json'); run=read(folder/'run_config.json')
 assert summary['config']==run['config']==name and summary['status']=='success'
 assert summary['hashes']['manifest']==sha(manifest)
 if reference is None: reference=summary['hashes']
 assert summary['hashes']==reference, 'Training data/code/segmenter provenance differs'
 args=run['args']; assert (args['seed'],args['grad_accumulation'],args['lr'],args['weight_decay'],args['max_steps'])==('0','16','0.0002','0.01','300')
 expected=(32,0) if name=='dfa32' else (5,1 if name=='forced5' else 0)
 assert (run['cfg']['top_k'],run['cfg']['forced_local'])==expected and run['cfg']['crops']
 curve=list(csv.DictReader((folder/'eval_curve.csv').open()))
 assert int(curve[-1]['optimizer_step'])==summary['optimizer_steps_run']
 assert summary['stopped_early'] and all(x['meets_criteria']=='1' for x in curve[-2:])
 for k in ['action_ce','token_acc','mean_bin_error','local_fraction_of_prefix']:
  assert abs(float(curve[-1][k])-summary['final'][k])<1e-10
 for path,expected_hash in summary['hashes']['code'].items():
  local=ROOT/'evidence/experiment-control/source'/path
  if local.exists(): assert sha(local)==expected_hash,path
  else: unverified.add(path)
 w=summary['wpos']; f=summary['final']
 if name=='forced5': assert f['local_fraction_of_prefix']==0.2 and w['ever_nonzero_micro_step'] and w['final_weight_norm']>0
 else: assert f['local_fraction_of_prefix']==0 and not w['ever_nonzero_micro_step'] and w['final_weight_norm']==0
 rows.append({'config':name,'optimizer_steps':summary['optimizer_steps_run'],**{k:f[k] for k in ['action_ce','token_acc','mean_bin_error','local_fraction_of_prefix']},'local_position_weight_norm':w['final_weight_norm'],'optimizer_steps_with_nonzero_local_gradient':w['optimizer_steps_with_nonzero_grad']})
with (ROOT/'short-diagnostic-results.csv').open('w',newline='') as stream:
 writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
report={'status':'summary_and_curve_consistency_verified','configs':rows,'shared_manifest_sha256':sha(manifest),'shared_frames_npz_sha256_recorded':reference['frames_npz'],'source_files_not_locally_present':sorted(unverified),'limitations':['Training-subset fit only; no closed-loop claim','Raw small-run tensors and frames NPZ not yet independently checked locally','One training seed, four demonstrations','Cross-episode heldout evaluation remains pending']}
if (E/'heldout-status.json').exists():
 assert read(E/'heldout-status.json')['status']=='complete'
 heldout_manifest=E/'heldout-subset/manifest.json'
 train=read(manifest); heldout=read(heldout_manifest)
 assert len(train['frames'])==len(heldout['frames'])==64
 assert heldout['excluded_training_manifest_sha256']==sha(manifest)
 assert train['dataset_source']['hf_dataset_sha']==heldout['dataset_source']['hf_dataset_sha']
 for key in ['episode_index_in_tfds_order','rgb224_sha256']:
  assert not ({f[key] for f in train['frames']} & {f[key] for f in heldout['frames']}), key
 heldout_rows=[]
 for name in ['dfa5','dfa32','forced5']:
  result=read(E/(name+'-heldout.json')); summary=read(E/'runs'/name/'summary.json')
  assert result['config']==name and result['training_steps']==summary['optimizer_steps_run']
  assert result['training_manifest_sha256']==sha(manifest)
  assert result['evaluation_manifest_sha256']==sha(heldout_manifest)
  assert result['checkpoint_hashes']['sparse_adapter.pt']==summary['checkpoint_sha256']['sparse_adapter.pt']
  heldout_rows.append({'config':name,**{k:result['metrics'][k] for k in ['action_ce','token_acc','all7_correct','mean_bin_error','local_fraction_of_prefix']}})
 with (ROOT/'short-diagnostic-heldout.csv').open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(heldout_rows[0]));writer.writeheader();writer.writerows(heldout_rows)
 report['heldout']={'status':'cross-episode provenance verified','manifest_sha256':sha(heldout_manifest),'results':heldout_rows}
 local_frames=E/'subset/frames.npz'
 if local_frames.exists() and (ROOT/'short-diagnostic-frame-audit.json').exists():
  frame_audit=read(ROOT/'short-diagnostic-frame-audit.json')
  assert sha(local_frames)==reference['frames_npz']==frame_audit['subset']['frames_npz_sha256']
  assert sha(E/'heldout-subset/frames.npz')==frame_audit['heldout-subset']['frames_npz_sha256']
  for name in ['dfa5','dfa32','forced5']:
   result=read(E/(name+'-heldout.json'))
   for checkpoint_file in (E/'runs'/name/'checkpoint_final').rglob('*'):
    if checkpoint_file.is_file(): assert sha(checkpoint_file)==result['checkpoint_hashes'][checkpoint_file.name]
  report['raw_local_backup']='Three checkpoint file sets and both 64-frame NPZ archives verified against recorded hashes; 512 per-frame image/action hashes separately checked'
  report['limitations'].remove('Raw small-run tensors and frames NPZ not yet independently checked locally')
 report['limitations'].remove('Cross-episode heldout evaluation remains pending')
 report['limitations'].append('Heldout metrics use teacher-forced action labels, not autonomous rollout outcomes')
 baseline_path=E/'heldout-initialization-baseline/preflight.json'
 if baseline_path.exists():
  baseline=read(baseline_path)
  assert baseline['passed'] and baseline['hashes']['manifest']==sha(heldout_manifest)
  report['heldout']['initialization_reference']={name:cfg['step0_eval'] for name,cfg in baseline['configs'].items()}
  report['heldout']['accuracy_change_percentage_points']={row['config']:100*(row['token_acc']-baseline['configs'][row['config']]['step0_eval']['token_acc']) for row in heldout_rows}
(ROOT/'short-diagnostic-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(rows,indent=2))
