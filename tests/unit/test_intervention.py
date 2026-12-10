"""Unit tests for AddVectorIntervention hook construction."""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from t2i_interp.accessors.accessor import IOType, ModuleAccessor
from t2i_interp.intervention import AddVectorIntervention
from t2i_interp.utils.trace import TraceDict


class _FakeT2I:
    pass


@pytest.mark.unit
def test_add_vector_intervention_shifts_module_output():
    linear = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.eye(4))
    acc = ModuleAccessor(linear, "site", IOType.OUTPUT)
    vec = torch.ones(4)
    intervention = AddVectorIntervention(
        vec,
        model=_FakeT2I(),
        accessors=[acc],
        start_step=0,
        end_step=10,
    )
    hooks = intervention.get_hooks()
    assert linear in hooks
    x = torch.zeros(1, 4)
    with TraceDict([linear], hooks):
        y = linear(x)
    torch.testing.assert_close(y, torch.ones(1, 4))
