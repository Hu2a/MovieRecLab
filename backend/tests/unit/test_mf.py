"""Independent numerical learning acceptance; intentionally red until Day04 is completed."""
import numpy as np
import pytest
import torch
from moviereclab.recsys.data.sampling import sample_negative
from moviereclab.recsys.recall.mf import MF, bpr_loss, score_all, train_epoch
from torch.utils.data import DataLoader, TensorDataset

pytestmark = [pytest.mark.learning, pytest.mark.day04]


def test_sampling_excludes_all_ratings_and_reproducible():
    seen = {7: {10, 20}}
    x = sample_negative([7]*100, {10, 20, 30, 40}, seen, 42)
    assert x.shape == (100,) and x.dtype == np.int64
    assert set(x) == {30, 40}
    assert np.array_equal(x, sample_negative([7]*100, {10, 20, 30, 40}, seen, 42))
    assert seen == {7: {10, 20}}


def test_sampling_empty_and_saturated():
    assert sample_negative([], [], {}, 42).shape == (0,)
    with pytest.raises(ValueError):
        sample_negative([7], {10}, {7: {10}}, 42)


def fixed():
    model = MF(2, 3, 2)
    with torch.no_grad():
        model.user_vectors.weight.copy_(torch.tensor([[1., 2.], [0., 1.]]))
        model.item_vectors.weight.copy_(torch.tensor([[1., 0.], [0., 2.], [1., 1.]]))
        model.item_bias.weight.copy_(torch.tensor([[.1], [.2], [.3]]))
    return model


def test_forward_shapes_and_values():
    m = fixed()
    assert torch.allclose(m(torch.tensor([0, 0, 1]), torch.tensor([0, 1, 2])),
                          torch.tensor([1.1, 4.2, 1.3]))
    assert m(torch.tensor([0]), torch.tensor([1])).shape == (1,)
    with pytest.raises(IndexError):
        m(torch.tensor([9]), torch.tensor([0]))


def test_bpr_stable_gradient_and_regularization():
    pos = torch.tensor([0., -1000.], requires_grad=True)
    neg = torch.tensor([0., 1000.], requires_grad=True)
    loss = bpr_loss(pos, neg, torch.tensor(2.), .1)
    assert loss.item() == pytest.approx((np.log(2)+2000)/2+.2, rel=1e-5)
    loss.backward()
    assert (pos.grad < 0).all() and (neg.grad > 0).all()


def test_score_all_known_and_history_embedding():
    m = fixed()
    values = score_all(m, 0, [1])
    assert values.shape == (3,) and not values.requires_grad and not m.training
    assert torch.allclose(values, torch.tensor([1.1, 4.2, 3.3]))
    assert torch.allclose(score_all(m, None, [0, 1]), torch.tensor([.6, 2.2, 1.8]))
    assert score_all(m, None, []) is None


def test_train_epoch_overfits_tiny_pairs_and_has_gradients():
    torch.manual_seed(42)
    m = MF(2, 4, 8)
    u = torch.tensor([0, 1]*16)
    pos = torch.tensor([0, 1]*16)
    neg = torch.tensor([2, 3]*16)
    loader = DataLoader(TensorDataset(u, pos, neg), batch_size=8)
    optimizer = torch.optim.Adam(m.parameters(), lr=.03)
    losses = [train_epoch(m, loader, optimizer, 1e-5) for _ in range(25)]
    assert all(np.isfinite(losses)) and losses[-1] < losses[0]*.3
    assert (m(u, pos) > m(u, neg)).all()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_train_empty_loader_rejected():
    m = MF(1, 2, 2)
    with pytest.raises(ValueError):
        train_epoch(m, [], torch.optim.Adam(m.parameters()))
