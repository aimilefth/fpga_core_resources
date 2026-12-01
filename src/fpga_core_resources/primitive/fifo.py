import math
from dataclasses import dataclass
from typing import ClassVar

from ..resources.resources import Architecture, Resources
from .primitive import Primitive

# A FIFO memory mode is:
#   (max_supported_bitwidth, max_supported_depth_per_unit, resource_cost_per_unit)
#
# Example:
#   (72, 512, 2)
# means this mode can implement up to 72-bit width and 512-depth per unit,
# and each unit costs 2 BRAM18-equivalent resources.
FifoMode = tuple[int, int, int]
FifoModes = tuple[FifoMode, ...]


@dataclass(frozen=True)
class _FifoFit:
    """
    Internal helper describing one physical FIFO memory used to implement part
    of a wider logical FIFO.

    Example:
        A requested 100-bit FIFO may be split into:
          - one 72-bit hardware FIFO
          - one 36-bit hardware FIFO carrying the remaining 28 requested bits

    Each of these entries is represented by one _FifoFit.
    """

    requested_bitwidth: int
    requested_depth: int
    hardware_bitwidth: int
    mode_depth: int
    cost_per_unit: int
    units_needed: int

    @property
    def hardware_depth(self) -> int:
        # If the requested depth exceeds the depth of one hardware unit,
        # multiple units are stacked/cascaded in depth.
        return self.mode_depth * self.units_needed

    @property
    def requested_size(self) -> int:
        return self.requested_bitwidth * self.requested_depth

    @property
    def hardware_size(self) -> int:
        return self.hardware_bitwidth * self.hardware_depth

    @property
    def resource_units(self) -> int:
        # Total BRAM/URAM resource cost for this FIFO width-slice.
        return self.cost_per_unit * self.units_needed

    def to_dict(self, resource_field: str) -> dict[str, object]:
        """
        Convert this individual fitted FIFO into a serializable dictionary.

        resource_field is either "BRAM" or "URAM", depending on the primitive.
        """
        return {
            "requested_bitwidth": self.requested_bitwidth,
            "requested_depth": self.requested_depth,
            "requested_size": self.requested_size,
            "hardware_bitwidth": self.hardware_bitwidth,
            "hardware_depth": self.hardware_depth,
            "hardware_size": self.hardware_size,
            "mode_depth": self.mode_depth,
            "cost_per_unit": self.cost_per_unit,
            "units_needed": self.units_needed,
            resource_field: self.resource_units,
            "efficiency": {
                "width_utilization": self.requested_bitwidth / self.hardware_bitwidth,
                "depth_utilization": self.requested_depth / self.hardware_depth,
                "size_utilization": self.requested_size / self.hardware_size,
            },
        }


def _fit_fifo_width(bitwidth: int, depth: int, modes: FifoModes) -> list[_FifoFit]:
    """
    Fit an arbitrary logical FIFO bitwidth into supported hardware FIFO modes.

    The modes are searched greedily:
      1. If the remaining width fits in one supported mode, choose the smallest
         hardware width that can hold it.
      2. If the remaining width does not fit in any single mode, use the largest
         available mode and continue fitting the leftover width.

    Example:
        bitwidth = 100
        modes include 36 and 72

        Iteration 1:
            100 does not fit in 72, so use 72.
            remaining = 28

        Iteration 2:
            28 fits in 36, so use 36.
            remaining = 0

        Result:
            two individual FIFO memories: 72-bit + 36-bit
    """
    sorted_modes = tuple(sorted(modes, key=lambda mode: mode[0]))
    if not sorted_modes:
        raise ValueError("No FIFO modes are available for this configuration")

    fits: list[_FifoFit] = []
    remaining_bitwidth = bitwidth

    while remaining_bitwidth > 0:
        # First try to find the smallest mode that can fit all remaining bits.
        selected_mode = next(
            (mode for mode in sorted_modes if mode[0] >= remaining_bitwidth),
            None,
        )

        if selected_mode is None:
            # Remaining width is larger than the maximum supported hardware width.
            # Consume one maximum-width FIFO and repeat for the leftover bits.
            selected_mode = sorted_modes[-1]
            requested_bitwidth = selected_mode[0]
        else:
            # Remaining width fits in this selected mode, so this is the last
            # width-slice needed.
            requested_bitwidth = remaining_bitwidth

        hardware_bitwidth, mode_depth, cost_per_unit = selected_mode

        # Depth stacking is independent for each width-slice.
        # Example:
        #   requested depth = 3000
        #   selected mode depth = 1024
        #   units_needed = ceil(3000 / 1024) = 3
        units_needed = math.ceil(depth / mode_depth)

        fits.append(
            _FifoFit(
                requested_bitwidth=requested_bitwidth,
                requested_depth=depth,
                hardware_bitwidth=hardware_bitwidth,
                mode_depth=mode_depth,
                cost_per_unit=cost_per_unit,
                units_needed=units_needed,
            )
        )

        remaining_bitwidth -= requested_bitwidth

    return fits


class FIFOBram(Primitive):
    """
    Models a Xilinx Ultrascale/Versal BRAM-backed FIFO.

    These use the single-port BRAM mode tables. A logical FIFO wider than one
    supported hardware width is split into multiple individual FIFO memories.

    On the Ultrascale, the FIFOs are hardened. On the Versal, they require some logic, which is not modeled in this version
    # TODO: Add logic of soft-FIFOs on Versal

    Resources are calculated in units of 18Kb BRAMs.
    - 18Kb FIFO mode = 1 BRAM unit
    - 36Kb FIFO mode = 2 BRAM units

    Example:
        100-bit, Versal BRAM FIFO:
          - 72-bit hardware FIFO, cost 2 BRAMs
          - 36-bit hardware FIFO carrying the remaining 28 bits, cost 1 BRAM
          - total resources: 3 BRAMs
          - individual_memories: 2

    Reference: https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Built-in-FIFO
    """

    # Configuration Table: (max_width, max_depth_per_unit, bram_18k_cost)
    #
    # For FIFOBram, use the single-port BRAM implementations.
    # UltraScale uses the Hardened Built-in FIFOs
    # Should it include the narrower 1-2bit implementations(?).
    MODES_1_PORT_ULTRASCALE: ClassVar[FifoModes] = (
        (4, 4096, 1),  # 18Kb TDP
        (9, 2048, 1),  # 18Kb TDP
        (18, 1024, 1),  # 18Kb TDP
        (36, 512, 1),  # 18Kb SDP (512 x 36)
        (72, 512, 2),  # 36Kb SDP (512 x 72)
    )

    # Versal BRAM model starts at 9-bit mode
    MODES_1_PORT_VERSAL: ClassVar[FifoModes] = (
        (9, 2048, 1),  # 18Kb TDP
        (18, 1024, 1),  # 18Kb TDP
        (36, 512, 1),  # 18Kb SDP (512 x 36)
        (72, 512, 2),  # 36Kb SDP (512 x 72)
    )

    MODES_BY_ARCHITECTURE: ClassVar[dict[Architecture, FifoModes]] = {
        Architecture.ultrascale: MODES_1_PORT_ULTRASCALE,
        Architecture.versal: MODES_1_PORT_VERSAL,
    }

    def __init__(self, architecture: Architecture, bitwidth: int, depth: int):
        self.bitwidth: int = bitwidth
        self.depth: int = depth
        self.size: int = self.bitwidth * self.depth

        # Filled during _calculate_resources().
        self._fifo_fits: list[_FifoFit] = []
        self._used_bitwidth: int = 0
        self._used_depth: int = 0
        self._used_size: int = 0

        self._validate_inputs(architecture)
        super().__init__(architecture)

    @classmethod
    def _modes_for(cls, architecture: Architecture) -> FifoModes:
        """
        Select the correct single-port BRAM FIFO mode table.
        """
        try:
            return cls.MODES_BY_ARCHITECTURE[architecture]
        except KeyError:
            raise ValueError(
                f"FIFOBram does not support architecture {architecture}"
            ) from None

    def _validate_inputs(self, architecture: Architecture) -> None:
        errors = []

        if self.bitwidth < 1:
            errors.append(f"`bitwidth` must be >= 1, got {self.bitwidth}")
        if self.depth < 1:
            errors.append(f"`depth` must be >= 1, got {self.depth}")

        if not errors:
            try:
                self._modes_for(architecture)
            except ValueError as exc:
                errors.append(str(exc))

        if errors:
            raise ValueError(
                "Invalid FIFOBram configuration:\n"
                + "\n".join(f"- {msg}" for msg in errors)
            )

    def _calculate_resources(self) -> None:
        modes = self._modes_for(self._architecture)

        # Split the logical FIFO width into one or more physical FIFO memories.
        self._fifo_fits = _fit_fifo_width(self.bitwidth, self.depth, modes)

        # Width-split FIFOs are placed in parallel, so aggregate width is the
        # sum of the selected hardware widths.
        self._used_bitwidth = sum(fit.hardware_bitwidth for fit in self._fifo_fits)

        # The logical FIFO depth is implemented by every width-slice.
        # If slices use different hardware modes, their allocated depths may differ.
        # Report the maximum allocated depth as the aggregate hardware depth.
        self._used_depth = max(fit.hardware_depth for fit in self._fifo_fits)

        # Hardware size is the sum of actual allocated storage across slices.
        # This can differ from _used_bitwidth * _used_depth when slices use modes
        # with different depth capacities.
        self._used_size = sum(fit.hardware_size for fit in self._fifo_fits)

        self._resources = Resources(
            architecture=self._architecture,
            FF=0,
            LUT=0,
            BRAM=sum(fit.resource_units for fit in self._fifo_fits),
            URAM=0,
            DSP=0,
        )

    def _generate_subclass_properties(self) -> None:
        self._properties.update(
            {
                "requested_bitwidth": self.bitwidth,
                "requested_depth": self.depth,
                "requested_size": self.size,
                "hardware_bitwidth": self._used_bitwidth,
                "hardware_depth": self._used_depth,
                "hardware_size": self._used_size,
                # Number of individual width-split FIFO memories.
                # This is intentionally not the same as total BRAM resource cost.
                "individual_memories": len(self._fifo_fits),
                "individual_memory_breakdown": [
                    fit.to_dict("BRAM") for fit in self._fifo_fits
                ],
                "efficiency": {
                    "width_utilization": self.bitwidth / self._used_bitwidth,
                    "depth_utilization": self.depth / self._used_depth,
                    "size_utilization": self.size / self._used_size,
                },
            }
        )


class FIFOUram(Primitive):
    """
    Models a Xilinx Ultrascale/Versal URAM-backed FIFO.

    URAM is modeled as single-port by default in this project.

    Resources are calculated in units of 288Kb URAMs.

    UltraScale:
        Mode: 72-bit width x 4096 depth, Cost 1.

    Versal:
        Multiple width/depth modes are available:
          - 9-bit  x 32768 depth
          - 18-bit x 16384 depth
          - 36-bit x 8192 depth
          - 72-bit x 4096 depth

    Wide logical FIFOs are split into multiple individual URAM FIFO memories.
    """

    # Configuration Table: (max_width, max_depth_per_unit, uram_cost)
    FIFO_MODES_SORTED_ULTRASCALE: ClassVar[FifoModes] = ((72, 4096, 1),)

    FIFO_MODES_SORTED_VERSAL: ClassVar[FifoModes] = (
        (9, 32768, 1),
        (18, 16384, 1),
        (36, 8192, 1),
        (72, 4096, 1),
    )

    MODES_BY_ARCHITECTURE: ClassVar[dict[Architecture, FifoModes]] = {
        Architecture.ultrascale: FIFO_MODES_SORTED_ULTRASCALE,
        Architecture.versal: FIFO_MODES_SORTED_VERSAL,
    }

    def __init__(self, architecture: Architecture, bitwidth: int, depth: int):
        self.bitwidth: int = bitwidth
        self.depth: int = depth
        self.size: int = self.bitwidth * self.depth

        # Filled during _calculate_resources().
        self._fifo_fits: list[_FifoFit] = []
        self._used_bitwidth: int = 0
        self._used_depth: int = 0
        self._used_size: int = 0

        self._validate_inputs(architecture)
        super().__init__(architecture)

    @classmethod
    def _modes_for(cls, architecture: Architecture) -> FifoModes:
        """
        Select the correct single-port URAM FIFO mode table.
        """
        try:
            return cls.MODES_BY_ARCHITECTURE[architecture]
        except KeyError:
            raise ValueError(
                f"FIFOUram does not support architecture {architecture}"
            ) from None

    def _validate_inputs(self, architecture: Architecture) -> None:
        errors = []

        if self.bitwidth < 1:
            errors.append(f"`bitwidth` must be >= 1, got {self.bitwidth}")
        if self.depth < 1:
            errors.append(f"`depth` must be >= 1, got {self.depth}")

        if not errors:
            try:
                self._modes_for(architecture)
            except ValueError as exc:
                errors.append(str(exc))

        if errors:
            raise ValueError(
                "Invalid FIFOUram configuration:\n"
                + "\n".join(f"- {msg}" for msg in errors)
            )

    def _calculate_resources(self) -> None:
        modes = self._modes_for(self._architecture)

        # Split the logical FIFO width into one or more URAM FIFO memories.
        self._fifo_fits = _fit_fifo_width(self.bitwidth, self.depth, modes)

        self._used_bitwidth = sum(fit.hardware_bitwidth for fit in self._fifo_fits)
        self._used_depth = max(fit.hardware_depth for fit in self._fifo_fits)
        self._used_size = sum(fit.hardware_size for fit in self._fifo_fits)

        self._resources = Resources(
            architecture=self._architecture,
            FF=0,
            LUT=0,
            BRAM=0,
            URAM=sum(fit.resource_units for fit in self._fifo_fits),
            DSP=0,
        )

    def _generate_subclass_properties(self) -> None:
        self._properties.update(
            {
                "requested_bitwidth": self.bitwidth,
                "requested_depth": self.depth,
                "requested_size": self.size,
                "hardware_bitwidth": self._used_bitwidth,
                "hardware_depth": self._used_depth,
                "hardware_size": self._used_size,
                # Number of individual width-split FIFO memories.
                # This is intentionally not the same as total URAM resource cost.
                "individual_memories": len(self._fifo_fits),
                "individual_memory_breakdown": [
                    fit.to_dict("URAM") for fit in self._fifo_fits
                ],
                "efficiency": {
                    "width_utilization": self.bitwidth / self._used_bitwidth,
                    "depth_utilization": self.depth / self._used_depth,
                    "size_utilization": self.size / self._used_size,
                },
            }
        )
