import pytest

from scripts.gymnasium_adaptive import next_trial, outcome, should_prune, study_allocations


def test_objective_encodes_lexicographic_order_with_equal_system_weights():
    limits = {"a": 4, "b": 8}
    seeds = [1]

    def score(a, b):
        rows = [(name, dict(success=hit, time_steps=step, normalized_tracking=tracking))
                for name, (hit, step, tracking) in zip(limits, (a, b))]
        return outcome(rows, limits, seeds)

    earlier = score((1, 1, 5), (0, 8, 5))
    later = score((1, 2, 0), (0, 8, 0))
    no_success = score((0, 4, 0), (0, 8, 0))
    assert earlier["value"] < later["value"] < no_success["value"]
    assert earlier["mean_normalized_time"] == pytest.approx(.625)
    assert score((1, 1, 3), (0, 8, 0))["value"] < earlier["value"]


def test_pruning_requires_strictly_losing_to_three_completed_trials():
    partial = [("system", {"success": 0})] * 2
    assert not should_prune(partial, [4, 4], 4)
    assert not should_prune(partial, [4, 3, 2], 4)
    assert should_prune(partial, [4, 4, 3], 4)
    assert study_allocations(["acrobot", "pendulum"], 50) == {"global": 25, "acrobot": 13, "pendulum": 12}


def test_persistent_pending_trial_resumes_without_extra_proposal(tmp_path):
    optuna = pytest.importorskip("optuna")
    storage = f"sqlite:///{tmp_path / 'studies.sqlite3'}"
    handle = optuna.create_study(storage=storage, study_name="study")
    distributions = {
        "horizon_multiplier": optuna.distributions.CategoricalDistribution([.5, 1., 2.]),
        "input_multiplier": optuna.distributions.FloatDistribution(.1, 10., log=True),
    }
    first = next_trial(handle, distributions, 1, 0)
    recovered = optuna.load_study(storage=storage, study_name="study")
    assert first == next_trial(recovered, distributions, 1, 0)
    recovered.tell(first[0], 1.)
    assert next_trial(recovered, distributions, 1, 0) is None
    assert len(recovered.get_trials()) == 1
