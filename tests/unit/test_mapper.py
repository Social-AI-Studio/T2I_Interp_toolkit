"""Unit tests for mapper modules (current constructor signatures)."""

from __future__ import annotations

import pytest
import torch

from t2i_interp.mapper import AffineMapper, MLPMapper, MLPMapperTwoHeads


@pytest.mark.unit
def test_affine_mapper_identity_init():
    mapper = AffineMapper(input_dim=6)
    x = torch.randn(3, 6)
    torch.testing.assert_close(mapper(x), x)


@pytest.mark.unit
def test_mlp_mapper_forward_and_grad():
    mapper = MLPMapper(input_dim=100, output_dim=10, hidden_dim=50)
    x = torch.randn(4, 100, requires_grad=True)
    out = mapper(x)
    assert out.shape == (4, 10)
    assert not torch.isnan(out).any()
    out.sum().backward()
    assert x.grad is not None
    assert all(p.grad is not None for p in mapper.parameters())


@pytest.mark.unit
@pytest.mark.parametrize("input_dim,hidden_dim,output_dim", [(128, 64, 10), (256, 128, 20)])
def test_mlp_mapper_various_dimensions(input_dim, hidden_dim, output_dim):
    mapper = MLPMapper(input_dim=input_dim, output_dim=output_dim, hidden_dim=hidden_dim)
    out = mapper(torch.randn(2, input_dim))
    assert out.shape == (2, output_dim)


@pytest.mark.unit
def test_mlp_mapper_two_heads():
    mapper = MLPMapperTwoHeads(input_dim=100, output_dims=[7, 3], hidden_dim=50)
    y1, y2 = mapper(torch.randn(4, 100))
    assert y1.shape == (4, 7)
    assert y2.shape == (4, 3)


@pytest.mark.unit
def test_mlp_mapper_two_heads_rejects_wrong_arity():
    with pytest.raises(AssertionError):
        MLPMapperTwoHeads(input_dim=8, output_dims=[4])


@pytest.mark.unit
def test_mlp_mapper_device_property():
    mapper = MLPMapper(input_dim=8, output_dim=4, hidden_dim=8)
    assert mapper.device.type == "cpu"
    if torch.cuda.is_available():
        mapper_cuda = mapper.to("cuda")
        assert mapper_cuda.device.type == "cuda"
        out = mapper_cuda(torch.randn(2, 8, device="cuda"))
        assert out.device.type == "cuda"
