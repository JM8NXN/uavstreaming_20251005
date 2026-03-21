import pytest

torch = pytest.importorskip("torch")

from onpolicy.algorithms.utils.distributions import Dirichlet


def test_dirichlet_distribution_sample_and_log_prob_are_well_formed():
    torch.manual_seed(0)
    head = Dirichlet(num_inputs=4, num_outputs=3, use_orthogonal=True, gain=0.01)
    x = torch.randn(5, 4)

    dist = head(x)
    sample = dist.sample()
    log_prob = dist.log_probs(sample)
    entropy = dist.entropy()

    assert sample.shape == (5, 3)
    assert torch.all(sample >= 0.0)
    assert torch.allclose(sample.sum(dim=-1), torch.ones(5), atol=1.0e-5)
    assert log_prob.shape == (5, 1)
    assert entropy.shape == (5,)
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(entropy).all()


def test_dirichlet_distribution_mode_uses_mean():
    torch.manual_seed(1)
    head = Dirichlet(num_inputs=3, num_outputs=4, use_orthogonal=True, gain=0.01)
    x = torch.randn(2, 3)

    dist = head(x)
    mode = dist.mode()

    assert torch.allclose(mode, dist.mean)
    assert torch.all(mode >= 0.0)
    assert torch.allclose(mode.sum(dim=-1), torch.ones(2), atol=1.0e-6)
