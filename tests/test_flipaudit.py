"""Unit tests: number words, the benchmark and its solvers, answer scoring, the estimators' unbiasedness
(checked exactly by enumerating binomial outcomes), calibration, the mixed model, and the text round trip."""
from itertools import product
from math import comb

import numpy as np
import pytest
from scipy.stats import binom

from flipaudit import metrics
from flipaudit.bench import VARIANTS, make_benchmark, make_item
from flipaudit.glmm import fit
from flipaudit.numbers import ordinal_suffix, ordinal_words, parse_words, words
from flipaudit.scoring import answer_line, confidence, normalise, score
from flipaudit.simulate import PROFILES, cell_means, simulate, simulate_text, truth
from flipaudit.solvers import digitize, validate


def test_number_words_round_trip():
    for n in list(range(0, 130)) + [347, 999, 1000, 1005, 12345, 99999]:
        assert parse_words(words(n)) == n
    assert words(347) == "three hundred and forty-seven"
    assert [ordinal_words(k) for k in (1, 2, 3, 5, 8, 9, 12, 20, 21)] == \
        ["first", "second", "third", "fifth", "eighth", "ninth", "twelfth", "twentieth", "twenty-first"]
    assert [ordinal_suffix(k) for k in (1, 2, 3, 4, 11, 12, 13, 21, 22)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd"]
    assert digitize("Amina has forty-two pencils and one hundred and five stamps.") == \
        "Amina has 42 pencils and 105 stamps."


def test_benchmark_is_deterministic_and_every_prompt_solves_from_its_text():
    a, b = make_benchmark(seed=11, per_cell=3), make_benchmark(seed=11, per_cell=3)
    assert a == b and len(a) == 4 * 5 * 3 * len(VARIANTS)
    res = validate(a)
    assert res["failures"] == [] and res["items"] == 60
    assert make_benchmark(seed=12, per_cell=3) != a


def test_each_item_has_six_same_answer_wordings_and_an_edited_control():
    for fam in ("shop", "order", "clock", "clubs"):
        rows = {r["variant"]: r for r in make_item(fam, 3, 0, 5)}
        assert set(rows) == set(VARIANTS)
        assert len({rows[v]["problem"] for v in VARIANTS}) == 7
        assert rows["changed"]["answer"] != rows["original"]["answer"]
        assert rows["changed"]["original_answer"] == rows["original"]["answer"]


def test_answer_extraction_and_normalisation():
    assert answer_line("blah\nAnswer: 42\nConfidence: 80%") == ("42", True)
    assert answer_line("**Final answer:** 1,204") == ("1,204", True)
    assert normalise("1,204 pencils", "integer") == "1204"
    assert normalise("forty-two", "integer") == "42"
    assert normalise("9:05 p.m.", "time") == "21:05"
    assert normalise("12:10 am", "time") == "00:10"
    assert normalise("7.45", "time") == "07:45"
    assert normalise("It is Kofi.", "name") == "Kofi"
    assert normalise("nobody", "name") is None
    assert confidence("Confidence: 85%") == pytest.approx(0.85)
    assert confidence("confidence - 0.6") == pytest.approx(0.6)
    assert np.isnan(confidence("no number here"))


def _exact_expectation(fun, p, n):
    """E[fun(k)] for k ~ Binomial(n, p) elementwise over a tuple of (p, n) pairs, by enumeration."""
    total = 0.0
    for ks in product(*[range(m + 1) for m in n]):
        w = np.prod([binom.pmf(k, m, q) for k, m, q in zip(ks, n, p)])
        total += w * fun(*ks)
    return total


def test_excess_flip_estimator_is_exactly_unbiased():
    for p0, pt, n0, nt in [(0.9, 0.4, 2, 3), (0.5, 0.5, 4, 4), (0.2, 0.95, 3, 2)]:
        def f(k0, kt):
            a, b = k0 / n0, kt / nt
            return (a - b) ** 2 - a * (1 - a) / (n0 - 1) - b * (1 - b) / (nt - 1)
        assert _exact_expectation(f, (p0, pt), (n0, nt)) == pytest.approx((p0 - pt) ** 2, abs=1e-12)


def test_disagreement_and_pass_k_estimators_are_exactly_unbiased():
    for p, n in [(0.3, 2), (0.7, 4), (0.95, 5)]:
        kap = _exact_expectation(lambda k: 2 * k * (n - k) / (n * (n - 1)), (p,), (n,))
        assert kap == pytest.approx(2 * p * (1 - p), abs=1e-12)
        for k in range(2, n + 1):
            pk = _exact_expectation(lambda c: comb(c, k) / comb(n, k), (p,), (n,))
            assert pk == pytest.approx(p ** k, abs=1e-12)


def test_estimators_track_the_truth_in_simulation():
    pr = PROFILES["brittle"]
    tr = truth(pr, n_items=200_000, ks=(4,))
    phi = [metrics.sensitivity(simulate(pr, 400, 4, s)[0])["average"]["phi"]["est"] for s in range(40)]
    assert abs(np.mean(phi) - tr["phi_avg"]) < 4 * np.std(phi) / np.sqrt(40)
    R, _ = simulate(pr, 1000, 4, 99)
    a = metrics.accuracy(R)["acc"]
    assert a["se"] > a["se_naive"]          # repeated samples of one problem are correlated


def test_invariant_model_has_no_sensitivity_and_the_test_holds_its_size():
    pr = PROFILES["invariant"]
    tr = truth(pr, n_items=20_000, ks=(4,))
    assert tr["phi_avg"] == 0 and tr["h_avg"] == 0 and tr["delta_avg"] == 0
    phi, rej = [], []
    for s in range(60):
        sens = metrics.sensitivity(simulate(pr, 200, 4, 500 + s)[0])["average"]
        phi.append(sens["phi"]["est"])
        rej.append(sens["h"]["p"] < 0.05)
    assert abs(np.mean(phi)) < 4 * np.std(phi) / np.sqrt(60)
    assert np.mean(rej) <= 0.15             # nominal 5%; 60 replicates


def test_cluster_debiased_calibration_finds_nothing_when_confidence_is_calibrated():
    pr = PROFILES["steady"]
    rej_iid, rej_cl = [], []
    for s in range(30):
        cal = metrics.calibration(simulate(pr, 500, 4, 1000 + s)[0])
        rej_iid.append(cal["spiegelhalter_iid_p"] < 0.05)
        rej_cl.append(cal["spiegelhalter_cluster_p"] < 0.05)
        assert cal["ce2_sq"] < cal["ce2_sq_iid"]
    assert np.mean(rej_cl) <= 0.2 < np.mean(rej_iid)
    assert np.allclose(cell_means(pr)[:, 0].mean(), 0.75)


def test_mixed_model_recovers_logit_scale_sensitivity():
    for name, lo, hi in (("steady", 0.15, 0.6), ("brittle", 1.05, 1.6)):
        R, _ = simulate(PROFILES[name], 600, 4, 3)
        g = fit(R.k, R.n, R.cell)
        assert g.converged and lo < g.sigma_u["est"] < hi
        assert g.sigma_u["lo_robust"] < g.sigma_u["est"] < g.sigma_u["hi_robust"]


def test_text_round_trip_matches_the_profile():
    rows = make_benchmark(seed=3, per_cell=4)
    resp = simulate_text(PROFILES["spiky"], rows, 3, 1)
    sc = score(resp, rows)
    assert sc.answer_line.all() and sc.confidence.notna().all()
    R = metrics.from_scored(sc)
    assert R.n.shape == (80, 6) and (R.n == 3).all() and (R.n_ch == 3).all()
    st = metrics.stale(R)["stale"]["est"]
    assert 0.05 < st < 0.3                  # the profile answers the unedited problem 15% of the time
