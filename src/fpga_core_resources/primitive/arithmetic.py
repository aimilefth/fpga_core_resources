from ..resources.resources import Architecture, Resources
from .primitive import Primitive


class MACFixed(Primitive):
    # For reference check https://docs.amd.com/v/u/en-US/ug579-ultrascale-dsp, DSP48E2 Operation Modes
    DSP_MAC_TABLE_ULTRASCALE = [
        ((27, 18), 1),
        ((35, 27), 2),
        ((44, 18), 2),
        ((52, 27), 3),
        ((61, 18), 3),
        ((44, 35), 4),
        ((69, 27), 4),
        ((78, 18), 4),
    ]

    DSP_MAC_TABLE_VERSAL = [((27, 24), 1)]

    def __init__(
        self,
        architecture: Architecture,
        a_bits: int,
        b_bits: int,
        acc_bits: int | None = None,
    ):
        self.a_bits: int = a_bits
        self.b_bits: int = b_bits
        self._validate_bits()
        self._high_bits: int = max(a_bits, b_bits)
        self._low_bits: int = min(a_bits, b_bits)
        self.acc_bits = a_bits + b_bits + 1 if acc_bits is None else acc_bits
        if self.acc_bits < 1:
            raise ValueError("acc_bits must be positive")
        # Call Primitive Initializer
        super().__init__(architecture)

    def _validate_bits(self) -> None:
        errors = []
        if self.a_bits < 1:
            errors.append(f"`a_bits` must be >= 1, got {self.a_bits}")
        if self.b_bits < 1:
            errors.append(f"`b_bits` must be >= 1, got {self.b_bits}")

        if errors:
            raise ValueError(
                "Invalid MACFixed configuration:\n"
                + "\n".join(f"- {msg}" for msg in errors)
            )

    def _calculate_resources(self) -> None:
        """
        Pick the smallest DSP configuration that can handle (high_bits, low_bits)
        and return a Resources object.

        The table entries are (max_high, max_low) -> dsp_count.
        If none match, fail explicitly.
        """

        dsp_used = None
        modes = {
            Architecture.ultrascale: self.DSP_MAC_TABLE_ULTRASCALE,
            Architecture.versal: self.DSP_MAC_TABLE_VERSAL,
        }[self._architecture]
        for (max_high, max_low), dsp_cnt in modes:
            # “can this DSP mode fit my operands?”
            if self._high_bits <= max_high and self._low_bits <= max_low:
                dsp_used = dsp_cnt
                break

        if dsp_used is None:
            raise ValueError(
                "Cannot map MACFixed operands to a supported DSP configuration.\n"
                f"- architecture: {self._architecture}\n"
                f"- requested bits: a_bits={self.a_bits}, b_bits={self.b_bits}"
            )

        self._resources = Resources(
            architecture=self._architecture,
            FF=0,
            LUT=0,
            BRAM=0,
            URAM=0,
            DSP=dsp_used,
        )

    def _generate_subclass_properties(self) -> None:
        self._properties.update(
            {
                "a_bits": self.a_bits,
                "b_bits": self.b_bits,
                "acc_bits": self.acc_bits,
            }
        )


class MACFloat32(Primitive):
    """FP32 multiply-accumulate resource model for supported architectures."""

    CONFIG_BY_ARCHITECTURE = {
        Architecture.versal: {
            "FF": 1,
            "LUT": 2,
            "DSP": 1,
            "MAC_II": 1,
        },
        Architecture.ultrascale: {
            "FF": 313,
            "LUT": 561,
            "DSP": 3,
            "MAC_II": 3,
        },
    }

    def __init__(self, architecture: Architecture):
        super().__init__(architecture)

    def _calculate_resources(self) -> None:
        config = self.CONFIG_BY_ARCHITECTURE[self._architecture]
        self._resources = Resources(
            architecture=self._architecture,
            FF=config["FF"],
            LUT=config["LUT"],
            BRAM=0,
            URAM=0,
            DSP=config["DSP"],
        )

    def _generate_subclass_properties(self) -> None:
        config = self.CONFIG_BY_ARCHITECTURE[self._architecture]
        self._properties.update({"MAC_II": config["MAC_II"]})
