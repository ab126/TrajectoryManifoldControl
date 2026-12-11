from dataclasses import replace

import numpy as np
import pytest

from scripts.gymnasium_policy_search import (
    DEFAULT, METHODS, order_candidates, project_candidates, resolve_config, schedule, score_episode, score_settings,
)
from src.gym_systems import TASKS
from src.gym_tmc import TMCConfig


def test_full_budget_and_disjoint_seed_banks():
    candidates, full = schedule("full")
    assert candidates == schedule("full")[0]
    assert candidates[DEFAULT] == {"horizon_multiplier": 1., "input_multiplier": 1.}
    assert [sum(c["horizon_multiplier"] == h for c in candidates.values()) for h in (.5, 1, 2)] == [8] * 3
    assert all(.1 <= c["input_multiplier"] <= 10 for c in candidates.values())
    assert list(map(len, full.values())) == [4, 12, 30]
    banks = [set(seeds) for profile in ("smoke", "pilot", "full") for seeds in schedule(profile)[1].values()]
    assert len(set.union(*banks)) == sum(map(len, banks))


def test_unsupported_stratum_is_balanced_across_supported_horizons():
    base = TMCConfig(6, 6, 12, 1, 1, .1, 2.)
    full, _ = schedule("full")
    projected = project_candidates(base, full, {"default": {"kind": "transition"}})
    assert projected[DEFAULT] == full[DEFAULT]
    assert [sum(c["horizon_multiplier"] == h for c in projected.values()) for h in (1, 2)] == [12, 12]
    assert all(projected[name]["input_multiplier"] == row["input_multiplier"] for name, row in full.items())


def test_fixed_horizon_and_unsupported_input_metric_aliases():
    base = TMCConfig(10, 4, 12, 1, 4, .1, 2.)
    default = dict(horizon_multiplier=1., input_multiplier=1.)
    proposal = dict(horizon_multiplier=.5, input_multiplier=5.)
    fixed = dict(kind="canonical_fixed_mlp", identity="ten", input_metric=dict(zip(METHODS, (True, False))))
    checkpoints = {"default": fixed, "10": fixed}
    default_id, _ = resolve_config(base, default, checkpoints, METHODS[1])
    pinned_id, pinned = resolve_config(base, proposal, checkpoints, METHODS[1])
    assert pinned_id == default_id
    assert pinned["settings"]["horizon"] == 10
    assert pinned["settings"]["action_weight"] == .1
    checkpoints["5"] = dict(fixed, identity="five")
    _, compatible = resolve_config(base, proposal, checkpoints, METHODS[0])
    assert compatible["settings"]["horizon"] == 5
    assert compatible["settings"]["action_weight"] == .5
    assert compatible["settings"]["replan"] == base.replan
    assert compatible["settings"]["knots"] == base.knots
    _, unsupported = resolve_config(replace(base, knots=8), proposal, checkpoints, METHODS[0])
    assert unsupported["settings"]["horizon"] == 10


def test_pendulum_dwell_wrapping_and_hard_failure_penalty():
    class Space:
        low = np.array([-2])
        high = np.array([2])

    task = TASKS["pendulum"]
    scores = score_settings("pendulum", task, dict(dwell=2, angle_tolerance=.2, speed_tolerance=.5))
    scores.update(time_limit=5)
    # The target and samples straddle the branch cut. The fast sample breaks dwell.
    target = [-1., -.01, 0.]
    slow = [-1., .01, .1]
    fast = [-1., .01, 1.]
    episode = dict(states=[target, slow, fast, slow, slow], tracking=[0] * 5, goal_samples=[True] * 4,
                   reference=target, actions=[[1]] * 4, terminated=False, solver_failed=False)
    observed = score_episode("pendulum", scores, episode, [], Space())
    assert observed["success_step"] == 4
    assert observed["normalized_time"] == .8
    assert observed["normalized_tracking"] == pytest.approx(.52)
    episode["solver_failed"] = True
    failed = score_episode("pendulum", scores, episode, [], Space())
    assert failed["success"] == 0
    assert failed["violations"] == 1
    assert failed["time_steps"] == 5
    assert failed["normalized_tracking"] == pytest.approx(1.52)


def test_selection_uses_lexicographic_scores_and_deduplicates_aliases():
    method = METHODS[0]
    aliases = {DEFAULT: "d", "a": "a", "alias": "a", "b": "b", "c": "c"}
    design = dict(systems={name: dict(aliases={method: aliases}) for name in ("one", "two")},
                  seeds={"tuning": [5]})
    outcomes = {"one": [(1, .8, .5), (1, .1, .8), (0, 1., 0.), (1, .1, .2)],
                "two": [(1, .8, .5), (0, 1., 0.), (1, .1, .8), (1, .1, .2)]}
    metrics = {}
    for name, scores in outcomes.items():
        for config, values in zip(("d", "a", "b", "c"), scores):
            metrics[method, name, config, "tuning", 5] = dict(zip(
                ("success", "normalized_time", "normalized_tracking"), values))
    assert order_candidates(design, "tuning", metrics, method, aliases, ("one", "two")) == ["c", DEFAULT, "a", "b"]
    assert order_candidates(design, "tuning", metrics, method, aliases, ("one",)) == ["c", "a", DEFAULT, "b"]


def test_fixed_checkpoint_loads_as_frozen_canonical_rollout(tmp_path):
    import torch

    from scripts.gymnasium_policy_search import load_model
    from scripts.gymnasium_study import digest
    from src.manifold_control import BehaviorDecoder

    horizon, x_dim, u_dim = 2, 2, 1
    decoder = BehaviorDecoder(4, 8, (5,))
    path = tmp_path / "fixed.pt"
    torch.save(dict(decoder_state_dict=decoder.state_dict(), alpha_dim=4, w_dim=8, hidden_dims=(5,)), path)
    checkpoint = dict(path=str(path), sha256=digest(path), kind="canonical_fixed_mlp", horizon=horizon,
                      state_dim=x_dim, action_dim=u_dim, hidden=[5])
    model = load_model(checkpoint, "cpu")
    x = torch.tensor([[2., 3.]])
    u = torch.tensor([[[.5], [.25]]])
    states = model.rollout(x, u)
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.parameters())
    torch.testing.assert_close(states[:, 0], x)
    torch.testing.assert_close(states[:, 1:].flatten(1), decoder(torch.cat((x, u.flatten(1)), dim=-1))[:, 4:])


def test_completed_split_is_reused(tmp_path, monkeypatch):
    from scripts import gymnasium_policy_search as search
    from scripts.gymnasium_study import save_json

    method, name, config_id, split, seed = METHODS[0], "pendulum", "base", "tuning", 4
    config = dict(settings=dict(horizon=6, action_weight=.1), checkpoint=dict(sha256="hash"))
    metrics = dict(success=1)
    system = dict(configs={method: {config_id: config}}, aliases={method: {DEFAULT: config_id}})
    manifest = dict(run_id="run", design=dict(device="cpu", systems={name: system}, seeds={split: [seed]}))
    file = search.episode_file(tmp_path, method, name, config_id, split, seed)
    file.parent.mkdir(parents=True)
    identity = search.row_identity("run", method, name, config_id, config, split, seed, "cpu")
    save_json(file, dict(**identity, metrics=metrics, reset_id="paired"))

    def unexpected_dispatch(*args):
        pytest.fail("A cached episode must not be dispatched")

    monkeypatch.setattr(search, "dispatch", unexpected_dispatch)
    assert search.run_split(tmp_path, manifest, split, {method: {name: [DEFAULT]}}, 1) == {
        (method, name, config_id, split, seed): metrics,
    }
