"""How often a wallet wins with one coin and side: recent results count more, short records less."""
from src.learning.forward_edge import recency_weighted_edge


def test_empty_returns_prior():
    assert recency_weighted_edge([], prior=0.5) == (0.5, 0.0)


def test_recent_wins_push_edge_up_and_more_evidence_less_shrinkage():
    e2, n2 = recency_weighted_edge([(0.0, 1.0)] * 2, half_life_days=14, shrinkage=10)
    e20, n20 = recency_weighted_edge([(0.0, 1.0)] * 20, half_life_days=14, shrinkage=10)
    assert 0.5 < e2 < e20          # more recent wins -> further above the 0.5 prior
    assert n20 > n2


def test_recent_losses_dominate_old_wins():
    # 5 fresh losses + 5 wins from ~100 days ago -> recency must drag edge < 0.5
    outcomes = [(0.0, 0.0)] * 5 + [(100.0, 1.0)] * 5
    edge, _ = recency_weighted_edge(outcomes, half_life_days=14, shrinkage=10)
    assert edge < 0.45, edge
