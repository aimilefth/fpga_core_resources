import pytest

from ..resources.resources import Architecture, Resources


class TestResources:
    def test_creation_and_zero(self):
        r = Resources(Architecture.ultrascale, FF=10, LUT=20, BRAM=1, URAM=0, DSP=2)
        assert r.FF == 10
        assert r.architecture == Architecture.ultrascale

    def test_equality(self):
        r1 = Resources(Architecture.ultrascale, 1, 1, 1, 1, 1)
        r2 = Resources(Architecture.ultrascale, 1, 1, 1, 1, 1)
        r3 = Resources(Architecture.ultrascale, 2, 2, 2, 2, 2)

        assert r1 == r2
        assert r1 != r3

    def test_addition(self):
        r1 = Resources(Architecture.ultrascale, 10, 10, 1, 0, 1)
        r2 = Resources(Architecture.ultrascale, 5, 5, 0, 1, 1)
        res = r1 + r2
        assert res.FF == 15
        assert res.BRAM == 1

    def test_multiplication_validation(self):
        r1 = Resources(Architecture.ultrascale, 10, 20, 1, 0, 2)

        # Valid
        res = r1 * 2
        assert res.FF == 20

        # Invalid: Negative multiplier
        with pytest.raises(ValueError, match="negative"):
            _ = r1 * -1

        # Invalid: Float multiplier (currently not supported by type hint/logic)
        # The code checks `isinstance(factor, int)` and returns NotImplemented otherwise
        with pytest.raises(TypeError):
            # Python raises TypeError when op returns NotImplemented and no reverse op exists
            _ = r1 * 1.5  # type: ignore

    def test_subtraction_floor(self):
        """Ensure subtraction checks for negative results."""
        r1 = Resources(Architecture.ultrascale, 10, 0, 0, 0, 0)
        r2 = Resources(Architecture.ultrascale, 15, 0, 0, 0, 0)
        with pytest.raises(ValueError):
            _ = r1 - r2
