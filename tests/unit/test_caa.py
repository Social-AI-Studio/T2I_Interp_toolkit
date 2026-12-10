"""Unit tests for CAA direction estimation and apply_steering."""

from __future__ import annotations

import torch
import pytest

from t2i_interp.linear_steering import CAA


@pytest.mark.unit
def test_caa_fit_is_normalized_mean_difference():
    pos = [torch.ones(4), torch.ones(4) * 3]
    neg = [torch.zeros(4), torch.zeros(4)]
    caa = CAA()
    vec = caa.fit(pos, neg, attr_name="layer")
    assert vec.shape[0] == 1
    torch.testing.assert_close(vec.norm(), torch.tensor(1.0), atol=1e-5, rtol=1e-5)
    assert "layer" in caa.steering_vecs
    expected = torch.ones(4) * 2
    expected = expected / expected.norm()
    torch.testing.assert_close(vec.squeeze(0), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.unit
def test_caa_fit_requires_positive_acts():
    with pytest.raises(ValueError):
        CAA().fit([], None)


@pytest.mark.unit
def test_caa_apply_steering_adds_scaled_vector():
    caa = CAA()
    vec = torch.ones(1, 4)
    acts = torch.zeros(2, 4)
    out = caa.apply_steering(acts.clone(), steering_vecs=[vec], alphas=[2.0])
    torch.testing.assert_close(out, torch.full((2, 4), 2.0))
