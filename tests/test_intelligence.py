import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from datagenesis.config import AdeaConfig, AdeaWeights
from datagenesis.intelligence import adea, signals, strategies
from datagenesis.intelligence.augment import quotas
from datagenesis.intelligence.neighbors import knn, normalise
from datagenesis.ml.metrics import classification, detection


def make(rng, n=300, classes=5, noise=0.0):
    """Gaussian clusters with a model that is right about the true class."""
    true = rng.integers(0, classes, n)
    emb = rng.normal(size=(classes, 16))[true] * 3 + rng.normal(size=(n, 16))
    logits = np.eye(classes)[true] * 3 + rng.normal(size=(n, classes))
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = true.copy()
    bad = rng.permutation(n)[: int(n * noise)]
    y[bad] = (y[bad] + rng.integers(1, classes, len(bad))) % classes
    return p, emb, y, true


@hsettings(max_examples=50, deadline=None)
@given(st.integers(2, 12), st.integers(1, 40), st.integers(0, 999))
def test_signals_stay_in_unit_interval(c, n, seed):
    r = np.random.default_rng(seed)
    p = r.dirichlet(np.full(c, 0.3), n)
    y = r.integers(0, c, n)
    for x in (signals.uncertainty(p), signals.difficulty(p, y), signals.noise_from_model(p, y, np.ones(n, bool))):
        assert (x >= 0).all() and (x <= 1).all()


def test_uncertainty_and_difficulty_extremes():
    p = np.array([[1.0, 0, 0], [1 / 3, 1 / 3, 1 / 3]])
    assert signals.uncertainty(p) == pytest.approx([0, 1])
    assert signals.difficulty(p[[0, 0]], np.array([0, 1])) == pytest.approx([0, 1])


def test_noise_signal_finds_flipped_labels(rng):
    p, emb, y, true = make(rng, 600, noise=0.15)
    s = signals.compute(p, emb, y, np.zeros(600, bool), AdeaConfig(), 0)
    d = detection(s.noise >= 0.7, y != true)
    assert d["precision"] > 0.9 and d["recall"] > 0.9


def test_neighbour_noise_does_not_flag_a_clean_rare_class(rng):
    emb = np.concatenate([rng.normal(size=(300, 8)) + 4, rng.normal(size=(12, 8)) - 4])
    y = np.array([0] * 300 + [1] * 12)
    sim, idx = knn(normalise(emb), 10)
    assert signals.noise_from_neighbours(sim, idx, y, 2)[300:].max() < 0.3


def test_knn_excludes_self_even_with_copies(rng):
    e = normalise(rng.normal(size=(40, 8)))
    e[5:20] = e[5]
    _, idx = knn(e, 5)
    assert (idx != np.arange(40)[:, None]).all()


def test_approximate_search_agrees_with_exact(rng):
    e = normalise(rng.normal(size=(3000, 32)))
    exact, approx = knn(e, 10)[1], knn(e, 10, exact_limit=100)[1]
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact, approx, strict=True)])
    assert recall > 0.85


def test_gradient_alignment_matches_autograd(rng):
    import torch
    n, c, d = 12, 4, 6
    h, hv = torch.randn(n, d, dtype=torch.double), torch.randn(9, d, dtype=torch.double)
    y, yv = torch.randint(0, c, (n,)), torch.tensor([0, 0, 1, 1, 1, 2, 3, 3, 3])
    w = torch.randn(c, d, dtype=torch.double, requires_grad=True)
    ce = torch.nn.functional.cross_entropy
    weight = 1 / torch.bincount(yv).double()[yv]
    probe = torch.autograd.grad((ce(hv @ w.T, yv, reduction="none") * weight).sum(), w)[0]
    want = [float((torch.autograd.grad(ce(h[i:i + 1] @ w.T, y[i:i + 1]), w)[0] * probe).sum()) for i in range(n)]
    with torch.no_grad():
        got = signals.gradient_alignment((h @ w.T).softmax(1).numpy(), h.numpy(), y.numpy(),
                                         (hv @ w.T).softmax(1).numpy(), hv.numpy(), yv.numpy())
    assert got == pytest.approx(want)


# -- selection -----------------------------------------------------------------------------------------------------
def setup(rng, n=300, noise=0.1, cfg=None):
    p, emb, y, true = make(rng, n, noise=noise)
    member = np.zeros(n, bool)
    member[rng.permutation(n)[:60]] = True
    cfg = cfg or AdeaConfig()
    return signals.compute(p, emb, y, member, cfg, 0), y, member, cfg, true


def test_selection_is_valid_and_deterministic(rng):
    s, y, member, cfg, _ = setup(rng)
    a = adea.select(s, y, member, 50, adea.prior(cfg), cfg)
    b = adea.select(s, y, member, 50, adea.prior(cfg), cfg)
    assert (a.chosen == b.chosen).all()
    assert len(set(a.chosen)) == 50 + len(a.pruned)
    assert not member[a.chosen].any() and member[a.pruned].all()
    assert (s.noise[a.chosen] < cfg.noise_threshold).all()
    assert np.isnan(a.utility[member]).all() and np.isfinite(a.utility[~member]).all()


def test_reported_utility_equals_the_formula(rng):
    s, y, member, cfg, _ = setup(rng)
    w = adea.prior(cfg)
    r = adea.select(s, y, member, 40, w, cfg)
    assert r.utility[~member] == pytest.approx((r.components @ (w * adea.SIGN))[~member])
    assert (r.components >= 0).all() and (r.components <= 1).all()


@pytest.mark.parametrize(("only", "check"), [
    ("uncertainty", lambda s, y, m, c: s.uncertainty[c].mean() > np.quantile(s.uncertainty[~m], 0.7)),
    ("rarity", lambda s, y, m, c: np.ptp(np.bincount(np.r_[y[m], y[c]])) <= 1),
])
def test_single_weight_drives_selection(rng, only, check):
    weights = dict.fromkeys(AdeaWeights.model_fields, 0.0) | {only: 1.0}
    cfg = AdeaConfig(weights=AdeaWeights(**weights))
    s, y, member, cfg, _ = setup(rng, 400, 0.0, cfg)
    r = adea.select(s, y, member, 60, adea.prior(cfg), cfg)
    assert check(s, y, member, r.chosen)


def test_redundancy_term_avoids_copies(rng):
    p, emb, y, _ = make(rng, 200)
    emb[100:], p[100:], y[100:] = emb[:100], p[:100], y[:100]           # every candidate exists twice
    member = np.zeros(200, bool)
    cfg = AdeaConfig()
    s = signals.compute(p, emb, y, member, cfg, 0)
    chosen = adea.select(s, y, member, 60, adea.prior(cfg), cfg).chosen
    assert len(set(chosen % 100)) == 60


def test_cooldown_penalty_discourages_rolled_back_samples(rng):
    s, y, member, cfg, _ = setup(rng)
    first = adea.select(s, y, member, 40, adea.prior(cfg), cfg).chosen
    pen = np.zeros(len(y))
    pen[first] = 5.0
    assert not set(first) & set(adea.select(s, y, member, 40, adea.prior(cfg), cfg, penalty=pen).chosen)


def test_weight_adaptation_follows_evidence(rng):
    cfg = AdeaConfig()
    base = adea.prior(cfg)
    x = rng.random((500, 6))
    gain = x[:, 0] - x[:, 5] + rng.normal(0, 0.1, 500)     # uncertainty helps, noise hurts
    w, reward = adea.adapt(base, x, gain, cfg)
    assert reward[0] > 0.5 and reward[5] > 0.5
    assert w[0] > base[0] and w[5] > base[5] and w[2] < base[2]
    assert w.sum() == pytest.approx(1) and (w > 0).all()


def test_weights_must_not_all_be_zero():
    with pytest.raises(ValueError):
        AdeaWeights(**dict.fromkeys(AdeaWeights.model_fields, 0.0))


def test_baselines(rng):
    s, y, member, _, _ = setup(rng)
    free = np.flatnonzero(~member)
    for picked in (strategies.random_choice(free, 50, rng), strategies.class_balanced(free, y, member, 50, rng),
                   strategies.uncertainty_only(free, s, 50), strategies.k_center(free, s, member, 50)):
        assert len(set(picked)) == 50 and not member[picked].any()
    balanced = strategies.class_balanced(free, y, member, 50, rng)
    assert np.ptp(np.bincount(np.r_[y[member], y[balanced]])) <= 1


def test_quotas_fill_only_classes_below_average():
    q = quotas(np.array([100, 50, 10]), 30)
    assert q.tolist() == [0, 0, 30]
    assert quotas(np.array([10, 10, 10]), 30).sum() == 0


def test_metrics_match_sklearn(rng):
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    y, p = rng.integers(0, 5, 200), rng.integers(0, 5, 200)
    m = classification(y, p, 5)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert m["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert m["recall"] == pytest.approx(recall_score(y, p, average=None), abs=1e-4)
