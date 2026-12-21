"""Write-once registers and per-slice configurations."""

from __future__ import annotations

import pytest

from src.onlineProcessor.slice_state import (
    RegisterStore,
    SliceState,
    SliceTable,
    WriteOnceViolation,
)


def test_a_store_starts_empty():
    store = RegisterStore()
    assert store.bound == frozenset()
    assert store.get("amount") is None


def test_binding_returns_a_new_store():
    store = RegisterStore()
    bound = store.bind("amount", 5)
    assert store.bound == frozenset()
    assert bound.bound == {"amount"}
    assert bound["amount"] == 5


def test_rebinding_the_same_value_is_a_no_op():
    """Not merely allowed — the identical object, so no step can quietly copy state."""
    store = RegisterStore().bind("amount", 5)
    assert store.bind("amount", 5) is store


def test_rebinding_a_different_value_is_a_violation():
    store = RegisterStore().bind("amount", 5)
    with pytest.raises(WriteOnceViolation):
        store.bind("amount", 6)


def test_the_mask_is_the_key_set_and_grows_only():
    store = RegisterStore()
    masks = []
    for name in ("a", "b", "c"):
        store = store.bind(name, 1)
        masks.append(store.bound)
    assert all(earlier <= later for earlier, later in zip(masks, masks[1:], strict=False))
    assert masks[-1] == {"a", "b", "c"}


def test_a_store_is_immutable():
    store = RegisterStore().bind("amount", 5)
    with pytest.raises(TypeError):
        store.values["amount"] = 6


def test_slices_are_independent():
    table = SliceTable(0)
    table = table.with_slice("a", SliceState(2, RegisterStore().bind("amount", 1)))
    assert table.of("b") == SliceState(0, slice_id="b")   # a fresh slice knows its id
    assert table.of("a").q == 2
    assert table.active == ("a",)


def test_slice_state_renders_readably():
    state = SliceState(3, RegisterStore().bind("amount", 5))
    assert str(state) == "(q3, {amount=5})"
