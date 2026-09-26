"""Real-simulator integration checks, deliberately not a learned-policy benchmark."""
import argparse
from pathlib import Path
import numpy as np

from dfavla.core import read_json, seed_all, write_json
from dfavla.experiment import verify_plan
from dfavla.simulator import configure_libero, get_suite, load_scene, make_env, restore, save_frame

p = argparse.ArgumentParser()
p.add_argument('--scenes', required=True)
p.add_argument('--libero', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
root, out = Path(args.scenes), Path(args.out)
plan = verify_plan(root)
configure_libero(args.libero, out.parent / '.libero')
suite = get_suite()
checks = []
for entry in plan['scenes']:
    meta, xml, state = load_scene(root / entry['path'])
    env, _ = make_env(suite.get_task(meta['task_id']))
    try:
        seed_all(meta['episode_seed']); env.seed(0)
        obs = restore(env, xml, state)
        assert obs['agentview_image'].shape == (256, 256, 3)
        actual = sum((env.sim.model.geom_id2name(g) or '').startswith('dfa_distractor_') for g in range(env.sim.model.ngeom))
        assert actual == meta['level']
        before = env.get_sim_state().copy()
        save_frame(env, out.parent / (meta['scene_id'] + '.png'), 1024)
        assert np.array_equal(before, env.get_sim_state()), 'Capturing a frame changed physics state'
        for _ in range(15):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        assert np.isfinite(env.get_sim_state()).all()
        # Camera images must be repeatable when restoring the same scene and state.
        restored = restore(env, xml, state)
        raw1 = restored['agentview_image'].copy()
        restored = restore(env, xml, state)
        assert np.array_equal(raw1, restored['agentview_image'])
        checks.append({'scene_id': meta['scene_id'], 'distractors': actual,
                       'state_finite_after_15_noops': True, 'render_preserves_state': True,
                       'initial_rgb_repeatable': True, 'policy_rgb_shape': [256, 256, 3]})
        print('Passed integration:', meta['scene_id'], flush=True)
    finally:
        env.close()
write_json(out, {'evidence_type': 'simulator_integration_test_not_policy_evaluation', 'checks': checks})
