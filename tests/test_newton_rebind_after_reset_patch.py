# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVBugs 7216433: a second hard ``sim.reset()`` on Newton raised ``ReferenceError`` in ``PHYSICS_READY``.

``PHYSICS_READY`` runs the rebind callback of an asset (order 0) before the asset's ``_initialize_callback`` (order 10)
re-creates the view that ``STOP`` dropped, and the asset data keeps only a weak proxy to that view. The maintained Lab
patch makes the rebind a no-op until the asset is initialized again. Exercised without Kit or Newton.
"""

import re
import subprocess
import textwrap
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "third_party/isaaclab_newton_rebind_after_reset.patch"
ASSETS = "source/isaaclab_newton/isaaclab_newton/assets/"
FILES = {
    "rigid_object": ASSETS + "rigid_object/rigid_object.py",
    "articulation": ASSETS + "articulation/articulation.py",
}


def preimage(tmp_path):
    """Rebuild the pre-patch lines each hunk needs, padded to their line numbers."""
    for section in PATCH.read_text().split("diff --git ")[1:]:
        relative = section.splitlines()[0].split()[0][2:]
        lines = []
        for hunk in re.split(r"(?m)^@@ ", section)[1:]:
            header, body = hunk.split("\n", 1)
            start = int(re.match(r"-(\d+)", header)[1])
            lines.extend(["# padding\n"] * (start - 1 - len(lines)))
            lines.extend(line[1:] for line in body.splitlines(keepends=True) if line.startswith((" ", "-")))
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(lines))


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("lab")
    preimage(tmp_path)
    subprocess.run(["git", "apply", str(PATCH)], cwd=tmp_path, check=True)
    return {name: (tmp_path / relative).read_text() for name, relative in FILES.items()}


def rebind_method(source):
    method = re.search(r"(?ms)^    def _rebind_simulation_data\(.*?(?=^    def )", source)
    assert method, "the patch must add _rebind_simulation_data"
    namespace = {}
    exec(textwrap.dedent(method[0]), namespace)
    return namespace["_rebind_simulation_data"]


class View:
    count = 1


class Data:
    def __init__(self, root_view):
        self._root_view = weakref.proxy(root_view)
        self.bound = 0

    def _create_simulation_bindings(self):
        _ = self._root_view.count  # raises ReferenceError once the view is gone
        self.bound += 1


class Asset:
    def __init__(self, rebind):
        self._rebind = rebind
        self._root_view = View()
        self._data = Data(self._root_view)
        self._is_initialized = True

    def stop(self):
        """What PhysicsEvent.STOP does to the asset."""
        self._is_initialized = False
        self._root_view = None

    def physics_ready_order_0(self):
        self._rebind(self)


@pytest.mark.parametrize("name", FILES)
def test_rebind_before_reinitialization_does_not_touch_the_dropped_view(patched, name):
    asset = Asset(rebind_method(patched[name]))
    asset.stop()
    asset.physics_ready_order_0()  # raised ReferenceError before the patch
    assert asset._data.bound == 0


@pytest.mark.parametrize("name", FILES)
def test_rebind_of_a_live_view_still_rebinds(patched, name):
    asset = Asset(rebind_method(patched[name]))
    asset.physics_ready_order_0()
    assert asset._data.bound == 1


@pytest.mark.parametrize("name", FILES)
def test_registration_uses_the_guarded_method_and_drops_the_previous_handle(patched, name):
    source = patched[name]
    assert "lambda _: self._data._create_simulation_bindings()" not in source
    assert "lambda _: self._rebind_simulation_data()" in source
    assert re.search(
        r"(?s)getattr\(self, \"_physics_ready_handle\", None\) is not None:\s+"
        r"self\._physics_ready_handle\.deregister\(\)",
        source,
    )


class Registry:
    """The part of SimulationManager the assets use: ordered callbacks, handles that deregister."""

    def __init__(self):
        self.callbacks = {}
        self._next = 0

    def register_callback(self, callback, event, order=0, name=None):
        self._next += 1
        cid = self._next
        self.callbacks[cid] = (event, callback, order, name)
        return SimpleNamespace(deregister=lambda: self.callbacks.pop(cid, None))

    def dispatch(self, event):
        # Like PhysicsManager.dispatch_event: a snapshot, run in order.
        for _event, callback, _order, _name in sorted(
            (entry for entry in self.callbacks.values() if entry[0] == event), key=lambda entry: entry[2]
        ):
            callback(None)

    def names(self):
        return sorted(name for _event, _callback, _order, name in self.callbacks.values() if name)


def registration(source, registry):
    """The patched registration block of ``_initialize_impl``, as a function of the asset."""
    block = re.search(r'(?ms)^        if getattr\(self, "_physics_ready_handle", None\).*?^        \)\n', source)
    assert block, "the patch must deregister the previous handle before registering"
    namespace = {"SimulationManager": registry, "PhysicsEvent": SimpleNamespace(PHYSICS_READY="ready")}
    exec("def register(self):\n" + block[0], namespace)
    return namespace["register"]


@pytest.mark.parametrize("name", FILES)
def test_repeated_hard_resets_keep_one_rebind_and_rebind_live_data(patched, name):
    registry = Registry()
    register = registration(patched[name], registry)
    rebind = rebind_method(patched[name])

    asset = SimpleNamespace(_is_initialized=False, _root_view=None, _data=None, cfg=SimpleNamespace(prim_path="/p"))
    asset._rebind_simulation_data = lambda: rebind(asset)

    def initialize_callback(_):  # AssetBase._initialize_callback, order 10
        if not asset._is_initialized:
            asset._root_view = View()
            asset._data = Data(asset._root_view)
            register(asset)
            asset._is_initialized = True

    registry.register_callback(initialize_callback, "ready", order=10, name=None)
    registry.dispatch("ready")  # first start
    for _ in range(3):
        # Hard reset: STOP drops the view, PHYSICS_READY rebinds (order 0) and then re-initializes (order 10).
        asset._is_initialized = False
        asset._root_view = None
        registry.dispatch("ready")
        assert asset._is_initialized and len(registry.names()) == 1

    # A model re-created under the live view rebinds its data exactly once.
    registry.dispatch("ready")
    assert asset._data.bound == 1


def test_setup_applies_the_patch():
    setup = (ROOT / "third_party/setup.sh").read_text()
    assert "${THIRD_PARTY_DIR}/isaaclab_newton_rebind_after_reset.patch" in setup
