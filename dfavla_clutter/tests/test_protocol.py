import numpy as np
import pytest
import xml.etree.ElementTree as ET

from dfavla.clutter import sample_layout, inject_xml
from dfavla.core import checked_action, digest, episode_seed
from dfavla.adapters import load_dfa, MissingDFAImplementation
from dfavla.report import paired_arrays, collect


def test_nested_layout_and_collisions():
    obstacles = [(0, 0, .1)]
    bounds = (-.3, .35, -.4, .4, .9)
    a = sample_layout(42, bounds, obstacles)
    assert a == sample_layout(42, bounds, obstacles)
    assert a != sample_layout(43, bounds, obstacles)
    for i, o in enumerate(a):
        assert np.hypot(o['x'], o['y']) > o['footprint'] + .1 + .025
        for p in a[:i]:
            assert np.hypot(o['x'] - p['x'], o['y'] - p['y']) > o['footprint'] + p['footprint'] + .025
    xml = '<mujoco><worldbody><body name="task"><joint name="original"/></body></worldbody></mujoco>'
    for d in (0, 3, 5, 8):
        root = ET.fromstring(inject_xml(xml, a, d))
        bodies = root.findall("./worldbody/body")[1:]
        assert [b.get("name") for b in bodies] == [x["name"] for x in a[:d]]
        assert len(root.findall('.//joint')) == 1  # state dimensions preserved
        assert all(b.find('geom').get('contype') == '1' for b in bodies)


def test_visual_only_protocol_preserves_geometry_but_disables_contacts():
    layout = sample_layout(42, (-.3, .35, -.4, .4, .9), [(0, 0, .1)])
    xml = '<mujoco><worldbody><body name="task"><joint name="original"/></body></worldbody></mujoco>'
    root = ET.fromstring(inject_xml(xml, layout, 3, physics='anchored_visual_only'))
    bodies = root.findall("./worldbody/body")[1:]
    assert len(bodies) == 3
    assert all(body.find('geom').get('contype') == '0' for body in bodies)
    assert all(body.find('geom').get('conaffinity') == '0' for body in bodies)


def test_impossible_placement_fails():
    with pytest.raises(RuntimeError):
        sample_layout(1, (-.1, .1, -.1, .1, .9), [(0, 0, 1)])


@pytest.mark.parametrize('action', [[0] * 6, [0] * 8, [np.nan] * 7, [np.inf] * 7, [2] * 7])
def test_bad_actions_rejected(action):
    with pytest.raises(ValueError):
        checked_action(action)


def test_missing_dfa_does_not_substitute_openvla():
    with pytest.raises(MissingDFAImplementation):
        load_dfa(None, None, 'cpu')


def test_incomplete_and_smoke_results_rejected(tmp_path):
    from dfavla.core import write_json
    write_json(tmp_path / 'run.json', dict(status='complete', evidence_type='smoke'))
    with pytest.raises(ValueError):
        collect(tmp_path)


def test_pairing_checks():
    # Unit-test-only synthetic records; never written to an experiment results directory.
    rows = [dict(task_id=0, seed=7, episode=0, level=d, success=True, layout8_hash='x') for d in (0, 3, 5, 8)]
    pairs, values = paired_arrays(rows, rows, [0, 3, 5, 8])
    assert values.shape == (2, 1, 4)
    with pytest.raises(ValueError):
        paired_arrays(rows, rows[:-1], [0, 3, 5, 8])
    bad = [dict(r, layout8_hash='y') for r in rows]
    with pytest.raises(ValueError):
        paired_arrays(rows, bad, [0, 3, 5, 8])


def test_seed_independent_of_model_and_level():
    assert episode_seed(7, 0, 1) == episode_seed(7, 0, 1)
    assert episode_seed(7, 0, 1) != episode_seed(17, 0, 1)


def test_sparse_policy_factory_documented():
    from dfavla.sparse_policy import load_sparse_policy
    assert callable(load_sparse_policy)
