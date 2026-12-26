import math

import numpy as np
import pytest

from medcal.metrics import Logistic, auroc, bins, brier, choose_threshold, ece, logit, upper_bound


def simulate(n, seed, overconfident=False):
    """Answers whose true chance of being right is known."""
    rng = np.random.default_rng(seed)
    true = rng.uniform(0.3, 0.99, n)
    right = rng.random(n) < true
    return (1 / (1 + np.exp(-(1.5 * logit(true) + 1.2))) if overconfident else true), right


def test_ece_by_hand():
    conf, right = [0.9] * 10 + [0.6] * 10, [1] * 8 + [0] * 2 + [1] * 6 + [0] * 4
    assert ece(conf, right, 2) == pytest.approx(0.05)  # gaps of 0.1 and 0, half the answers each
    assert sum(b["n"] for b in bins(conf, right)) == 20


def test_ties_do_not_depend_on_order():
    conf, right = np.array([0.8] * 50 + [0.9] * 50), np.array([1, 0] * 50)
    order = np.random.default_rng(0).permutation(100)
    assert ece(conf, right) == pytest.approx(ece(conf[order], right[order]))


def test_ece_separates_honest_from_overconfident():
    assert ece(*simulate(20000, 0)) < 0.02
    assert ece(*simulate(20000, 0, overconfident=True)) > 0.08


def test_auroc_and_brier():
    assert auroc([0.9, 0.8, 0.2], [1, 1, 0]) == 1.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert math.isnan(auroc([0.5, 0.6], [0, 0]))
    assert brier([1.0, 0.5], [1, 0]) == pytest.approx(0.125)


def test_recalibration_fixes_overconfidence_on_new_answers():
    c, r = simulate(3000, 1, overconfident=True)
    new, new_right = simulate(20000, 2, overconfident=True)
    fixed = Logistic().fit(logit(c), r).predict(logit(new))
    assert ece(fixed, new_right) < 0.03 < 0.08 < ece(new, new_right)


def test_logistic_handles_a_constant_feature_and_one_class():
    assert Logistic().fit(np.ones((20, 1)), [1, 0] * 10).predict([[1.0]])[0] == pytest.approx(0.5, abs=1e-3)
    assert Logistic().fit(np.arange(20.0), [1] * 20).predict([[5.0]])[0] > 0.9


@pytest.mark.filterwarnings("error")
def test_logistic_converges_when_almost_everything_is_right():
    """Two groups, 285 answers at 95% right and 15 at 40%. The fit must land near those rates."""
    x = np.r_[np.ones(285), np.zeros(15)]
    y = np.r_[np.ones(271), np.zeros(14), np.ones(6), np.zeros(9)]
    m = Logistic(ridge=0.01).fit(x, y)
    assert m.predict([[1.0]])[0] == pytest.approx(271 / 285, abs=0.01)
    assert m.predict([[0.0]])[0] == pytest.approx(0.40, abs=0.02)
    # A start this lopsided, with repeated features, is where undamped steps diverged.
    three = Logistic().fit(np.c_[x, x, x], y).predict([[1.0] * 3, [0.0] * 3])
    assert three[0] > 0.9 > 0.6 > three[1]


def test_upper_bound_known_values():
    assert upper_bound(0, 90) == pytest.approx(1 - 0.05 ** (1 / 90), abs=1e-6)
    assert upper_bound(3, 100) == pytest.approx(0.0757, abs=5e-4)
    assert upper_bound(0, 0) == 1.0


@pytest.mark.parametrize("a, b, at_least", [(6, 0.8, 0.9), (4, 1.2, 0.3)])  # models that are right 88% and 77% of the time
def test_threshold_guarantee_holds(a, b, at_least):
    """The true error above the chosen threshold may pass 10% in only about 5% of repeated calibrations."""
    rng = np.random.default_rng(1)
    new = rng.beta(a, b, 50_000)  # each answer's true chance of being right
    found = broken = 0
    for _ in range(300):
        c = rng.beta(a, b, 300)
        t = choose_threshold(c, rng.random(300) < c, max_error=0.10)
        if t is not None:
            found += 1
            broken += (1 - new[new >= t]).mean() > 0.10
    assert found / 300 >= at_least
    assert broken / 300 <= 0.08  # 5%, plus room for simulation noise


def test_no_threshold_when_the_model_is_bad():
    rng = np.random.default_rng(0)
    assert choose_threshold(rng.uniform(0.5, 1, 300), rng.random(300) < 0.5, 0.10) is None
