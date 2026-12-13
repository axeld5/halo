"""Regression tests for the opt-in microbatch activation policy."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from spire_halo.training.halo_distill import check_resume_options, checkpoint_options, select_activation_mode
from spire_halo.training.soft_distill import SoftDistillConfig


def test_policy_threshold_and_default():
    m = Mock(is_gradient_checkpointing=True)
    select_activation_mode(m, 1, 0)
    select_activation_mode(m, 501, 500)
    assert not m.mock_calls
    select_activation_mode(m, 500, 500)
    m.gradient_checkpointing_disable.assert_called_once_with()
    m.is_gradient_checkpointing = False
    select_activation_mode(m, 499, 500)
    m.gradient_checkpointing_enable.assert_not_called()
    select_activation_mode(m, 501, 500)
    m.gradient_checkpointing_enable.assert_called_once_with(gradient_checkpointing_kwargs={"use_reentrant": False})


def test_resume_limit(tmp_path):
    cfg = SoftDistillConfig(model_name_or_path="x")
    with pytest.raises(ValueError):
        replace(cfg, retain_activation_slots=-1)
    legacy = checkpoint_options(cfg)
    del legacy["retain_activation_slots"]
    p = tmp_path / "distill_options.json"
    p.write_text(json.dumps(legacy))
    check_resume_options(tmp_path, cfg)
    active = replace(cfg, retain_activation_slots=4096)
    with pytest.raises(ValueError):
        check_resume_options(tmp_path, active)
    p.write_text(json.dumps(checkpoint_options(active)))
    check_resume_options(tmp_path, active)
    with pytest.raises(ValueError):
        check_resume_options(tmp_path, cfg)
