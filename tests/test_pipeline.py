"""
Tests for Pipeline.concat (and its ``+`` operator alias).
"""

import pytest

from tiamat.pipeline import Pipeline
from tiamat.readers.factory import get_reader


class _DummyTransformer:
    """Minimal transformer stand-in; identity is all concat cares about."""


def _custom_reader_factory(fname, **kwargs):
    raise NotImplementedError("not meant to be called in concat tests")


def _other_reader_factory(fname, **kwargs):
    raise NotImplementedError("not meant to be called in concat tests")


class TestConcat:
    """Tests for Pipeline.concat."""

    def test_transformers_are_concatenated_in_order(self):
        """Resulting transformers are self's followed by other's, preserving order."""
        t1, t2, t3 = _DummyTransformer(), _DummyTransformer(), _DummyTransformer()
        left = Pipeline(transformers=[t1, t2])
        right = Pipeline(transformers=[t3])

        combined = left.concat(right)

        assert combined.transformers == [t1, t2, t3]

    def test_add_operator_delegates_to_concat(self):
        """The ``+`` operator produces the same result as concat."""
        t1, t2 = _DummyTransformer(), _DummyTransformer()
        left = Pipeline(transformers=[t1])
        right = Pipeline(transformers=[t2])

        assert (left + right).transformers == left.concat(right).transformers

    def test_concat_returns_new_pipeline_without_mutating_operands(self):
        """concat does not mutate either input pipeline."""
        t1, t2 = _DummyTransformer(), _DummyTransformer()
        left = Pipeline(transformers=[t1])
        right = Pipeline(transformers=[t2])

        combined = left.concat(right)

        assert combined is not left and combined is not right
        assert left.transformers == [t1]
        assert right.transformers == [t2]

    def test_non_pipeline_raises(self):
        """Concatenating with a non-Pipeline raises NotImplementedError."""
        left = Pipeline()
        with pytest.raises(NotImplementedError, match="cannot add pipeline"):
            left.concat("not a pipeline")

    def test_reader_factory_defaults_to_get_reader_when_neither_customized(self):
        """When both operands use the default reader, the result does too."""
        combined = Pipeline().concat(Pipeline())
        assert combined.reader_factory is get_reader

    def test_reader_factory_takes_self_when_only_self_customized(self):
        """self's custom reader_factory is used when other uses the default."""
        left = Pipeline(reader_factory=_custom_reader_factory)
        combined = left.concat(Pipeline())
        assert combined.reader_factory is _custom_reader_factory

    def test_reader_factory_takes_other_when_only_other_customized(self):
        """other's custom reader_factory is used when self uses the default."""
        right = Pipeline(reader_factory=_other_reader_factory)
        combined = Pipeline().concat(right)
        assert combined.reader_factory is _other_reader_factory

    def test_reader_factory_prefers_other_when_both_customized(self):
        """other's reader_factory takes precedence when both are customized."""
        left = Pipeline(reader_factory=_custom_reader_factory)
        right = Pipeline(reader_factory=_other_reader_factory)
        combined = left.concat(right)
        assert combined.reader_factory is _other_reader_factory

    @pytest.mark.parametrize(
        "left_flag,right_flag,expected",
        [
            (False, False, False),
            (True, False, True),
            (False, True, True),
            (True, True, True),
        ],
    )
    def test_auto_register_is_logical_or(self, left_flag, right_flag, expected):
        """auto_register_default_readers is the logical OR of both operands."""
        left = Pipeline(auto_register_default_readers=left_flag)
        right = Pipeline(auto_register_default_readers=right_flag)
        assert left.concat(right).auto_register_default_readers is expected

    def test_metadata_overrides_are_merged(self):
        """Non-overlapping metadata_overrides keys from both operands are merged."""
        left = Pipeline(metadata_overrides={"a": 1})
        right = Pipeline(metadata_overrides={"b": 2})
        assert left.concat(right).metadata_overrides == {"a": 1, "b": 2}

    def test_metadata_overrides_other_takes_precedence_on_conflict(self):
        """On key conflict, other's metadata_overrides value wins."""
        left = Pipeline(metadata_overrides={"a": 1, "shared": "left"})
        right = Pipeline(metadata_overrides={"shared": "right"})
        assert left.concat(right).metadata_overrides == {"a": 1, "shared": "right"}
