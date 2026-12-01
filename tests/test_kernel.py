import pytest

from ..kernel.kernel import Kernel, KernelUse, PrimitiveUse
from ..primitive.primitive import Primitive
from ..resources.resources import Architecture, Resources

# --- Mocks for Testing ---


class MockPrimitive(Primitive):
    """A primitive that always costs 10 LUTs."""

    def _calculate_resources(self):
        self._resources = Resources(
            self._architecture, FF=0, LUT=10, BRAM=0, URAM=0, DSP=0
        )

    def _generate_subclass_properties(self):
        pass


class MockSubKernel(Kernel):
    """A subkernel that always costs 5 FFs (overhead) + 0 primitives."""

    def _calculate_primitives(self):
        self._primitives = {}

    def _calculate_subkernels(self):
        self._subkernels = {}

    def _calculate_kernel_specific_resources(self):
        self._kernel_specific_resources = Resources(
            self._architecture, FF=5, LUT=0, BRAM=0, URAM=0, DSP=0
        )

    def _generate_subclass_properties(self):
        self._properties["my_prop"] = "sub"


class TopKernel(Kernel):
    def _calculate_primitives(self):
        self._primitives = {
            "p1": PrimitiveUse(MockPrimitive(self._architecture), count=2)
        }

    def _calculate_subkernels(self):
        self._subkernels = {"k1": KernelUse(MockSubKernel(self._architecture), count=3)}

    def _calculate_kernel_specific_resources(self):
        self._kernel_specific_resources = Resources(
            self._architecture, FF=0, LUT=100, BRAM=0, URAM=0, DSP=0
        )

    def _generate_subclass_properties(self):
        self._properties["my_prop"] = "top"


class NestedKernel(Kernel):
    """Wraps TopKernel to test multi-level hierarchy."""

    def _calculate_primitives(self):
        self._primitives = {}

    def _calculate_subkernels(self):
        # 2 instances of TopKernel
        self._subkernels = {
            "top_inst": KernelUse(TopKernel(self._architecture), count=2)
        }

    def _calculate_kernel_specific_resources(self):
        self._kernel_specific_resources = Resources.zero(self._architecture)

    def _generate_subclass_properties(self):
        pass


# --- Tests ---


class TestKernelLogic:
    def test_resource_aggregation(self):
        top = TopKernel(Architecture.ultrascale)
        # Primitives: 2 * 10 LUT = 20 LUT
        # Subkernels: 3 * 5 FF   = 15 FF
        # Overhead:   100 LUT
        # Total:      120 LUT, 15 FF
        res = top.resources
        assert res.LUT == 120
        assert res.FF == 15

    def test_nested_aggregation(self):
        nested = NestedKernel(Architecture.ultrascale)
        # TopKernel costs: 120 LUT, 15 FF.
        # Nested uses 2x TopKernel.
        # Total: 240 LUT, 30 FF.
        res = nested.resources
        assert res.LUT == 240
        assert res.FF == 30

    def test_properties_immutability(self):
        """Ensure accessing .properties returns a DEEP copy"""
        top = TopKernel(Architecture.ultrascale)
        props1 = top.properties

        # Modify top level
        props1["new_key"] = 123
        # Modify nested level (crucial for deep copy test)
        props1["subkernels"]["k1"]["new_sub_key"] = 999

        props2 = top.properties
        assert "new_key" not in props2
        assert "new_sub_key" not in props2["subkernels"]["k1"]

    def test_validation_negative_counts(self):
        """Test the __post_init__ validation in PrimitiveUse/KernelUse"""
        # Test PrimitiveUse validation
        with pytest.raises(ValueError, match="count must be >= 0"):
            PrimitiveUse(MockPrimitive(Architecture.ultrascale), count=-1)

        with pytest.raises(TypeError, match="count must be an int"):
            PrimitiveUse(MockPrimitive(Architecture.ultrascale), count="10")  # type: ignore

        # Test KernelUse validation
        with pytest.raises(ValueError, match="count must be >= 0"):
            KernelUse(MockSubKernel(Architecture.ultrascale), count=-5)
