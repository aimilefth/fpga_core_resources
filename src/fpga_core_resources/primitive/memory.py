import math
from dataclasses import dataclass
from typing import ClassVar

from ..resources.resources import Architecture, Resources
from .primitive import Primitive

# A memory mode is:
#   (max_supported_bitwidth, max_supported_depth_per_unit, resource_cost_per_unit)
#
# Example:
#   (72, 512, 2)
# means this mode can implement up to 72-bit width and 512-depth per unit,
# and each unit costs 2 BRAM18-equivalent resources.
MemoryMode = tuple[int, int, int]
MemoryModes = tuple[MemoryMode, ...]

BRAM_BITS_PER_UNIT = 18 * 1024
URAM_BITS_PER_UNIT = 288 * 1024


def _pipo_resource_units(units: int) -> int:
    """
    The allocated number of memory resources is always rounded up
    to the next power of 2.
    """
    if units <= 1:
        return units

    return 1 << (units - 1).bit_length()


@dataclass(frozen=True)
class _MemoryFit:
    """
    Internal helper describing one physical memory slice used to implement part
    of a wider logical memory.

    Example:
        A requested 100-bit memory may be split into:
          - one 72-bit hardware memory
          - one 36-bit hardware memory carrying the remaining 28 requested bits

    Each of these entries is represented by one _MemoryFit.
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
        # Total BRAM/URAM resource cost for this memory slice.
        return self.cost_per_unit * self.units_needed

    def to_dict(self, resource_field: str) -> dict[str, object]:
        """
        Convert this individual fitted memory into a serializable dictionary.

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


def _fit_memory_width(
    bitwidth: int, depth: int, modes: MemoryModes
) -> list[_MemoryFit]:
    """
    Fit an arbitrary logical memory bitwidth into supported hardware memory modes.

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
            two individual memories: 72-bit + 36-bit
    """
    sorted_modes = tuple(sorted(modes, key=lambda mode: mode[0]))
    if not sorted_modes:
        raise ValueError("No memory modes are available for this configuration")

    fits: list[_MemoryFit] = []
    remaining_bitwidth = bitwidth

    while remaining_bitwidth > 0:
        # First try to find the smallest mode that can fit all remaining bits.
        selected_mode = next(
            (mode for mode in sorted_modes if mode[0] >= remaining_bitwidth),
            None,
        )

        if selected_mode is None:
            # Remaining width is larger than the maximum supported hardware width.
            # Consume one maximum-width memory and repeat for the leftover bits.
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
            _MemoryFit(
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


class RAMBram(Primitive):
    """
    Models Xilinx Ultrascale/Versal Block RAM (BRAM).
    Supports Single Port (1) and Dual Port (2) configurations.

    Resources are calculated in units of 18Kb BRAMs.
    - 18Kb unit = Cost 1
    - 36Kb unit = Cost 2

    Logic distinguishes between SDP (Simple Dual Port / Single Port) modes which allow
    wider data widths (up to 72 bits), and TDP (True Dual Port) modes which are limited
    to 36 bits (on 36Kb blocks) or 18 bits (on 18Kb blocks).

    If the requested bitwidth is wider than one available hardware mode, the logical
    memory is split into multiple individual memories.

    Example:
        100-bit, 1-port Versal BRAM:
          - 72-bit hardware memory, cost 2 BRAMs
          - 36-bit hardware memory carrying the remaining 28 bits, cost 1 BRAM
          - total resources: 3 BRAMs
          - individual_memories: 2

    Reference: https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/Block-RAM-Summary
    Reference: https://docs.amd.com/r/en-US/am007-versal-memory/Block-RAM-Summary

    """

    # Sorted by Width Ascending.
    # (max_width, max_depth_per_unit, cost_per_unit)

    # Modes available when ports=1 (or Simple Dual Port)
    # Includes TDP modes (as they can be used as single port) + SDP-only wide modes.
    # 18Kb SDP max width is 36. 36Kb SDP max width is 72.
    MODES_1_PORT_ULTRASCALE: ClassVar[MemoryModes] = (
        (1, 16384, 1),  # 18Kb TDP
        (2, 8192, 1),  # 18Kb TDP
        (4, 4096, 1),  # 18Kb TDP
        (9, 2048, 1),  # 18Kb TDP
        (18, 1024, 1),  # 18Kb TDP
        (36, 512, 1),  # 18Kb SDP (512 x 36)
        (72, 512, 2),  # 36Kb SDP (512 x 72)
    )

    # Modes available when ports=2 (True Dual Port)
    # Max width is strictly limited compared to SDP.
    # 18Kb TDP max width is 18. 36Kb TDP max width is 36.
    MODES_2_PORT_ULTRASCALE: ClassVar[MemoryModes] = (
        (1, 16384, 1),  # 18Kb TDP
        (2, 8192, 1),  # 18Kb TDP
        (4, 4096, 1),  # 18Kb TDP
        (9, 2048, 1),  # 18Kb TDP
        (18, 1024, 1),  # 18Kb TDP
        (36, 1024, 2),  # 36Kb TDP (1024 x 36)
    )

    MODES_1_PORT_VERSAL: ClassVar[MemoryModes] = (
        (9, 2048, 1),  # 18Kb TDP
        (18, 1024, 1),  # 18Kb TDP
        (36, 512, 1),  # 18Kb SDP (512 x 36)
        (72, 512, 2),  # 36Kb SDP (512 x 72)
    )

    MODES_2_PORT_VERSAL: ClassVar[MemoryModes] = (
        (9, 2048, 1),  # 18Kb TDP
        (18, 1024, 1),  # 18Kb TDP
        (36, 1024, 2),  # 36Kb TDP (1024 x 36)
    )

    MODES_BY_ARCHITECTURE_AND_PORT: ClassVar[
        dict[Architecture, dict[int, MemoryModes]]
    ] = {
        Architecture.ultrascale: {
            1: MODES_1_PORT_ULTRASCALE,
            2: MODES_2_PORT_ULTRASCALE,
        },
        Architecture.versal: {
            1: MODES_1_PORT_VERSAL,
            2: MODES_2_PORT_VERSAL,
        },
    }

    def __init__(
        self, architecture: Architecture, bitwidth: int, depth: int, ports: int = 1
    ):
        self.bitwidth: int = bitwidth
        self.depth: int = depth
        self.ports: int = ports
        self.size: int = self.bitwidth * self.depth

        # Filled during _calculate_resources().
        self._memory_fits: list[_MemoryFit] = []
        self._used_bitwidth: int = 0
        self._used_depth: int = 0
        self._used_size: int = 0

        self._validate_inputs(architecture)
        super().__init__(architecture)

    @classmethod
    def _modes_for(cls, architecture: Architecture, ports: int) -> MemoryModes:
        """
        Select the correct BRAM mode table for the requested architecture and ports.
        """
        try:
            return cls.MODES_BY_ARCHITECTURE_AND_PORT[architecture][ports]
        except KeyError:
            raise ValueError(
                "Unsupported RAMBram configuration: "
                f"architecture={architecture}, ports={ports}"
            ) from None

    def _validate_inputs(self, architecture: Architecture) -> None:
        errors = []

        if self.bitwidth < 1:
            errors.append(f"`bitwidth` must be >= 1, got {self.bitwidth}")
        if self.depth < 1:
            errors.append(f"`depth` must be >= 1, got {self.depth}")
        if self.ports not in (1, 2):
            errors.append(f"`ports` must be 1 or 2, got {self.ports}")

        if not errors:
            try:
                self._modes_for(architecture, self.ports)
            except ValueError as exc:
                errors.append(str(exc))

        if errors:
            raise ValueError(
                "Invalid RAMBram configuration:\n"
                + "\n".join(f"- {msg}" for msg in errors)
            )

    def _calculate_resources(self) -> None:
        modes = self._modes_for(self._architecture, self.ports)

        # Split the logical memory width into one or more physical memories.
        self._memory_fits = _fit_memory_width(self.bitwidth, self.depth, modes)

        # Width-split memories are placed in parallel, so aggregate width is the
        # sum of the selected hardware widths.
        self._used_bitwidth = sum(fit.hardware_bitwidth for fit in self._memory_fits)

        # The logical memory depth is implemented by every width-slice.
        # If slices use different hardware modes, their allocated depths may differ.
        # Report the maximum allocated depth as the aggregate hardware depth.
        self._used_depth = max(fit.hardware_depth for fit in self._memory_fits)

        # Hardware size is the sum of the actual allocated storage across slices.
        # This can differ from _used_bitwidth * _used_depth when slices use modes
        # with different depth capacities.
        self._used_size = sum(fit.hardware_size for fit in self._memory_fits)

        self._resources = Resources(
            architecture=self._architecture,
            FF=0,
            LUT=0,
            BRAM=sum(fit.resource_units for fit in self._memory_fits),
            URAM=0,
            DSP=0,
        )

    def _generate_subclass_properties(self) -> None:
        self._properties.update(
            {
                "requested_bitwidth": self.bitwidth,
                "requested_depth": self.depth,
                "requested_ports": self.ports,
                "requested_size": self.size,
                "hardware_bitwidth": self._used_bitwidth,
                "hardware_depth": self._used_depth,
                "hardware_size": self._used_size,
                # Number of individual width-split memories.
                # This is intentionally not the same as total BRAM resource cost.
                "individual_memories": len(self._memory_fits),
                "individual_memory_breakdown": [
                    fit.to_dict("BRAM") for fit in self._memory_fits
                ],
                "efficiency": {
                    "width_utilization": self.bitwidth / self._used_bitwidth,
                    "depth_utilization": self.depth / self._used_depth,
                    "size_utilization": self.size / self._used_size,
                },
            }
        )


class RAMUram(Primitive):
    """
    Models Xilinx Ultrascale/Versal UltraRAM (URAM) memory.

    Resources are calculated in units of 288Kb URAMs.

    UltraScale:
        Mode: 72-bit width x 4096 depth, Cost 1.

    Versal:
        Multiple width/depth modes are available:
          - 9-bit  x 32768 depth
          - 18-bit x 16384 depth
          - 36-bit x 8192 depth
          - 72-bit x 4096 depth

    Wide logical memories are split into multiple individual URAM memories.

    Example:
        100-bit Versal URAM:
          - 72-bit hardware memory
          - 36-bit hardware memory carrying the remaining 28 bits
          - total resources: 2 URAMs
          - individual_memories: 2

    Reference: https://docs.amd.com/r/en-US/ug573-ultrascale-memory-resources/UltraRAM-Summary
    Reference: https://docs.amd.com/r/en-US/am007-versal-memory/UltraRAM-Summary
    """

    URAM_MODES_SORTED_ULTRASCALE: ClassVar[MemoryModes] = ((72, 4096, 1),)

    URAM_MODES_SORTED_VERSAL: ClassVar[MemoryModes] = (
        (9, 32768, 1),
        (18, 16384, 1),
        (36, 8192, 1),
        (72, 4096, 1),
    )

    MODES_BY_ARCHITECTURE: ClassVar[dict[Architecture, MemoryModes]] = {
        Architecture.ultrascale: URAM_MODES_SORTED_ULTRASCALE,
        Architecture.versal: URAM_MODES_SORTED_VERSAL,
    }

    def __init__(
        self, architecture: Architecture, bitwidth: int, depth: int, ports: int = 1
    ):
        self.bitwidth: int = bitwidth
        self.depth: int = depth
        self.ports: int = ports
        self.size: int = self.bitwidth * self.depth

        # Filled during _calculate_resources().
        self._memory_fits: list[_MemoryFit] = []
        self._used_bitwidth: int = 0
        self._used_depth: int = 0
        self._used_size: int = 0

        self._validate_inputs(architecture)
        super().__init__(architecture)

    @classmethod
    def _modes_for(cls, architecture: Architecture) -> MemoryModes:
        """
        Select the correct URAM mode table for the requested architecture.
        """
        try:
            return cls.MODES_BY_ARCHITECTURE[architecture]
        except KeyError:
            raise ValueError(
                f"RAMUram does not support architecture {architecture}"
            ) from None

    def _validate_inputs(self, architecture: Architecture) -> None:
        errors = []

        if self.bitwidth < 1:
            errors.append(f"`bitwidth` must be >= 1, got {self.bitwidth}")
        if self.depth < 1:
            errors.append(f"`depth` must be >= 1, got {self.depth}")

        # Keep the existing single-port requirement.
        # Large widths are supported by width-splitting, not by changing ports.
        if self.ports != 1:
            errors.append(f"`ports` must be 1, got {self.ports}")

        if not errors:
            try:
                self._modes_for(architecture)
            except ValueError as exc:
                errors.append(str(exc))

        if errors:
            raise ValueError(
                "Invalid RAMUram configuration:\n"
                + "\n".join(f"- {msg}" for msg in errors)
            )

    def _calculate_resources(self) -> None:
        modes = self._modes_for(self._architecture)

        # Split the logical memory width into one or more URAM-width memories.
        self._memory_fits = _fit_memory_width(self.bitwidth, self.depth, modes)

        self._used_bitwidth = sum(fit.hardware_bitwidth for fit in self._memory_fits)
        self._used_depth = max(fit.hardware_depth for fit in self._memory_fits)
        self._used_size = sum(fit.hardware_size for fit in self._memory_fits)

        self._resources = Resources(
            architecture=self._architecture,
            FF=0,
            LUT=0,
            BRAM=0,
            URAM=sum(fit.resource_units for fit in self._memory_fits),
            DSP=0,
        )

    def _generate_subclass_properties(self) -> None:
        self._properties.update(
            {
                "requested_bitwidth": self.bitwidth,
                "requested_depth": self.depth,
                "requested_ports": self.ports,
                "requested_size": self.size,
                "hardware_bitwidth": self._used_bitwidth,
                "hardware_depth": self._used_depth,
                "hardware_size": self._used_size,
                # Number of individual width-split memories.
                # This is intentionally not the same as total URAM resource cost.
                "individual_memories": len(self._memory_fits),
                "individual_memory_breakdown": [
                    fit.to_dict("URAM") for fit in self._memory_fits
                ],
                "efficiency": {
                    "width_utilization": self.bitwidth / self._used_bitwidth,
                    "depth_utilization": self.depth / self._used_depth,
                    "size_utilization": self.size / self._used_size,
                },
            }
        )


class PIPOBram(RAMBram):
    """
    BRAM-backed PIPO memory.

    First use the normal RAMBram fitting logic, then enforce the PIPO
    requirement that the total BRAM count is a power of 2.
    """

    def _calculate_resources(self) -> None:
        # Calculate the normal RAM allocation first.
        super()._calculate_resources()

        self._base_resource_units = self._resources.BRAM
        self._allocated_resource_units = _pipo_resource_units(self._base_resource_units)
        self._padding_resource_units = (
            self._allocated_resource_units - self._base_resource_units
        )

        # Include the BRAM capacity added only because of PIPO rounding.
        self._allocated_hardware_size = (
            self._used_size + self._padding_resource_units * BRAM_BITS_PER_UNIT
        )

        self._resources = Resources(
            architecture=self._architecture,
            FF=self._resources.FF,
            LUT=self._resources.LUT,
            BRAM=self._allocated_resource_units,
            URAM=self._resources.URAM,
            DSP=self._resources.DSP,
        )

    def _generate_subclass_properties(self) -> None:
        # Generate the normal RAMBram properties first.
        super()._generate_subclass_properties()

        # hardware_size must now describe the actual PIPO allocation.
        self._properties["hardware_size"] = self._allocated_hardware_size

        # Width/depth utilization still describe the RAM fitting geometry.
        # Size utilization must include the PIPO padding.
        self._properties["efficiency"]["size_utilization"] = (
            self.size / self._allocated_hardware_size
        )

        self._properties.update(
            {
                "pipo": True,
                "pipo_resource_allocation": {
                    "requested_BRAM": self._base_resource_units,
                    "allocated_BRAM": self._allocated_resource_units,
                    "padding_BRAM": self._padding_resource_units,
                    "padding_size_bits": (
                        self._padding_resource_units * BRAM_BITS_PER_UNIT
                    ),
                    "resource_utilization": (
                        self._base_resource_units / self._allocated_resource_units
                    ),
                },
            }
        )


class PIPOUram(RAMUram):
    """
    URAM-backed PIPO memory.

    First use the normal RAMUram fitting logic, then enforce the PIPO
    requirement that the total URAM count is a power of 2.
    """

    def _calculate_resources(self) -> None:
        # Calculate the normal RAM allocation first.
        super()._calculate_resources()

        self._base_resource_units = self._resources.URAM
        self._allocated_resource_units = _pipo_resource_units(self._base_resource_units)
        self._padding_resource_units = (
            self._allocated_resource_units - self._base_resource_units
        )

        # Include the URAM capacity added only because of PIPO rounding.
        self._allocated_hardware_size = (
            self._used_size + self._padding_resource_units * URAM_BITS_PER_UNIT
        )

        self._resources = Resources(
            architecture=self._architecture,
            FF=self._resources.FF,
            LUT=self._resources.LUT,
            BRAM=self._resources.BRAM,
            URAM=self._allocated_resource_units,
            DSP=self._resources.DSP,
        )

    def _generate_subclass_properties(self) -> None:
        # Generate the normal RAMUram properties first.
        super()._generate_subclass_properties()

        # hardware_size must describe the actual PIPO allocation.
        self._properties["hardware_size"] = self._allocated_hardware_size

        self._properties["efficiency"]["size_utilization"] = (
            self.size / self._allocated_hardware_size
        )

        self._properties.update(
            {
                "pipo": True,
                "pipo_resource_allocation": {
                    "requested_URAM": self._base_resource_units,
                    "allocated_URAM": self._allocated_resource_units,
                    "padding_URAM": self._padding_resource_units,
                    "padding_size_bits": (
                        self._padding_resource_units * URAM_BITS_PER_UNIT
                    ),
                    "resource_utilization": (
                        self._base_resource_units / self._allocated_resource_units
                    ),
                },
            }
        )
