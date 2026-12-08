import pytest
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from eta_ctrl.common.callbacks import CallbackEnvironment, merge_callbacks
from eta_ctrl.common.sb3_extensions.callbacks import SaveVecNormalizeCallback


class _DummyCallback(BaseCallback):
    def _on_step(self) -> bool:
        return True


class TestCallbackEnvironmentStringRepresentations:
    """Tests for CallbackEnvironment.__str__ and __repr__."""

    def test_str(self):
        assert str(CallbackEnvironment(plot_interval=10)) == "CallbackEnvironment(rendering every 10 episode(s))"

    def test_repr(self):
        assert repr(CallbackEnvironment(plot_interval=10)) == "CallbackEnvironment(plot_interval=10)"


class TestSaveVecNormalizeCallbackStringRepresentations:
    """Tests for SaveVecNormalizeCallback.__str__ and __repr__."""

    def test_str(self, tmp_path):
        path = tmp_path / "vec_normalize.pkl"
        assert str(SaveVecNormalizeCallback(save_path=path)) == f"SaveVecNormalizeCallback(saving to '{path}')"

    def test_repr(self, tmp_path):
        path = tmp_path / "vec_normalize.pkl"
        expected = f"SaveVecNormalizeCallback(save_path='{path}', verbose=1)"
        assert repr(SaveVecNormalizeCallback(save_path=path, verbose=1)) == expected


class TestMergeCallbacks:
    def test_empty(self):
        merged = merge_callbacks()

        assert isinstance(merged, CallbackList)
        assert merged.callbacks == []

    def test_none_is_skipped(self):
        cb = _DummyCallback()

        assert merge_callbacks(None, cb, None).callbacks == [cb]

    def test_nested_lists_are_flattened_in_order(self):
        cb_a, cb_b, cb_c, cb_d = (_DummyCallback() for _ in range(4))

        assert merge_callbacks(cb_a, [cb_b, [None, cb_c]], [], cb_d).callbacks == [cb_a, cb_b, cb_c, cb_d]

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="Invalid callback type"):
            merge_callbacks(_DummyCallback(), "not a callback")
