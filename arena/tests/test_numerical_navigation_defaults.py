# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise numerical embodiment defaults with CPU-only collaborators."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from i4h_arena.medical.newton_catheter_physics import CatheterRodSpec, numerical_iteration_settings


def numerical_embodiments(monkeypatch, shared_iterations=32):
    class CatheterEmbodiment:
        def __init__(self, **kwargs):
            self.rod_spec = CatheterRodSpec(contact_coupling_iterations=shared_iterations)
            self.scene_config = SimpleNamespace()
            self.action_config = SimpleNamespace(catheter=SimpleNamespace())

    class FrankaCatheterEmbodiment(CatheterEmbodiment):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.rod_spec.rigid_bodies_enabled = True

    dependencies = {
        "i4h_isaaclab.component": {"I4hComponent": SimpleNamespace, "I4hComponentCfg": SimpleNamespace},
        "i4h_isaaclab.manager": {"I4hHostMixin": type("I4hHostMixin", (), {})},
        "isaaclab_arena.environments.isaaclab_arena_manager_based_env": {
            "IsaacLabArenaManagerBasedRLEnv": type("IsaacLabArenaManagerBasedRLEnv", (), {})
        },
        "i4h_arena.embodiments.catheter": {"CatheterEmbodiment": CatheterEmbodiment},
        "i4h_arena.embodiments.franka_catheter": {
            "FrankaCatheterEmbodiment": FrankaCatheterEmbodiment,
            "ArmDrivenCatheterAction": type("ArmDrivenCatheterAction", (), {}),
        },
        "i4h_arena.medical.navigation_settling": {"SettledNavigationMixin": type("SettledNavigationMixin", (), {})},
        "i4h_arena.medical.numerical_catheter": {"NumericalCatheterAssetCfg": SimpleNamespace},
    }
    for name, exports in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(exports)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).parents[1] / "i4h_arena/envcfg/endoluminal_navigation/numerical.py"
    spec = importlib.util.spec_from_file_location("numerical_defaults_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("shared_iterations", [32, 16])
@pytest.mark.parametrize("mounted", [False, True])
def test_reduced_budget_is_only_applied_to_free_numerical_navigation(monkeypatch, mounted, shared_iterations):
    module = numerical_embodiments(monkeypatch, shared_iterations)
    if mounted:
        embodiment = module.NumericalFrankaCatheterEmbodiment(patient_twin_manifest="patient_twin.yaml")
    else:
        embodiment = module.NumericalCatheterEmbodiment()
    expected = {
        "contact_coupling_iterations": 8 if mounted else 16,
        "vessel_sweeps": 4 if mounted else 1,
        "vessel_pre_sweeps": 4 if mounted else 1,
        "containment_passes": 2 if mounted else 1,
    }
    assert numerical_iteration_settings(embodiment.rod_spec, environ={}) == expected
    asset_spec = embodiment.scene_config.catheter.rod_spec
    assert asset_spec is not embodiment.rod_spec
    for name in ("vessel_sweeps", "vessel_pre_sweeps", "containment_passes"):
        assert getattr(asset_spec, name) == expected[name]
    shared = CatheterRodSpec()
    assert shared.contact_coupling_iterations == 32
    assert (shared.vessel_sweeps, shared.vessel_pre_sweeps, shared.containment_passes) == (4, 4, 2)


@pytest.mark.parametrize("mounted", [False, True])
def test_explicit_experiment_overrides_remain_effective_for_both_embodiments(monkeypatch, mounted):
    module = numerical_embodiments(monkeypatch)
    if mounted:
        embodiment = module.NumericalFrankaCatheterEmbodiment(patient_twin_manifest="patient_twin.yaml")
    else:
        embodiment = module.NumericalCatheterEmbodiment()
    overridden = {
        "I4H_CATHETER_CONTACT_ITERATIONS": "32",
        "I4H_CATHETER_VESSEL_SWEEPS": "2",
        "I4H_CATHETER_VESSEL_PRE_SWEEPS": "0",
        "I4H_CATHETER_CONTAINMENT_PASSES": "3",
    }
    assert numerical_iteration_settings(embodiment.rod_spec, environ=overridden) == {
        "contact_coupling_iterations": 32,
        "vessel_sweeps": 2,
        "vessel_pre_sweeps": 0,
        "containment_passes": 3,
    }
