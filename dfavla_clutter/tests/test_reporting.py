"""Synthetic unit fixtures are confined to pytest temporary directories, never deliverables."""
import numpy as np
import pytest
from PIL import Image
from dfavla.core import file_hash, write_json
from dfavla.report import plot_runs, comparison, collect


def fixture_run(root, model):
    root.mkdir()
    levels = [0, 3, 5, 8]
    for task in range(2):
        for level in levels:
            name = f'task{task:02d}_seed7_ep000_d{level}'
            ep = root / name; ep.mkdir()
            np.save(ep / 'actions.npy', np.zeros((1, 7)))
            Image.new('RGB', (16, 16), 'gray').save(ep / 'step0000.png')
            write_json(ep / 'episode.json', dict(
                scene_id=name, model=model, task_id=task, seed=7, episode=0, level=level,
                layout8_hash='unit-test-only', success=(task == 0), steps=1,
                status='completed', evidence_type='real_policy_rollout', plan_hash='unit-test-only',
                actions_sha256=file_hash(ep / 'actions.npy'),
                frames={'step0000.png': file_hash(ep / 'step0000.png')}))
    write_json(root / 'run.json', dict(model=model, status='complete', expected_episodes=8,
               evidence_type='real_policy_rollout', plan_hash='unit-test-only', config={'levels': levels}))


def test_reporting_pipeline_only_in_temporary_test_directory(tmp_path):
    a, b, out = tmp_path / 'a', tmp_path / 'b', tmp_path / 'test-only-plots'
    fixture_run(a, 'openvla'); fixture_run(b, 'dfa')
    plot_runs(a, b, out)
    from dfavla.core import read_json
    s = read_json(out / 'statistics.json')
    assert all(x['success_rate'] == .5 for x in s['summary'])
    comparison(a, b, 'task00_seed7_ep000_d5', 0, out / 'test-comparison')
    assert (out / 'success_vs_clutter.svg').exists()
    with pytest.raises(ValueError, match='No exact frame'):
        comparison(a, b, 'task00_seed7_ep000_d5', 50, out / 'absent')


def test_tampered_action_log_is_rejected(tmp_path):
    root = tmp_path / 'a'; fixture_run(root, 'openvla')
    np.save(root / 'task00_seed7_ep000_d5' / 'actions.npy', np.ones((1, 7)))
    with pytest.raises(ValueError, match='hash mismatch'):
        collect(root)
