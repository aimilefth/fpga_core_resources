from dataclasses import dataclass
from enum import Enum


class Architecture(str, Enum):
    ultrascale = "ultrascale"
    versal = "versal"


RESOURCE_FIELDS: tuple[str, ...] = ("FF", "LUT", "BRAM", "URAM", "DSP")


@dataclass(frozen=True, slots=True)
class Resources:
    architecture: Architecture
    FF: int
    LUT: int
    BRAM: int
    URAM: int
    DSP: int

    # Remove this if negative resources make sense in some workflow
    def __post_init__(self):
        for field in RESOURCE_FIELDS:
            if getattr(self, field) < 0:
                raise ValueError(f"{field} cannot be negative")

    @classmethod
    def zero(cls, architecture: Architecture) -> "Resources":
        return cls(architecture, 0, 0, 0, 0, 0)

    def _check_arch(self, other: "Resources"):
        if self.architecture != other.architecture:
            raise ValueError(
                f"Architecture mismatch: {self.architecture} vs {other.architecture}"
            )

    def __add__(self, other):
        if not isinstance(other, Resources):
            return NotImplemented
        # optional: enforce same architecture
        self._check_arch(other)
        return Resources(
            architecture=self.architecture,
            FF=self.FF + other.FF,
            LUT=self.LUT + other.LUT,
            BRAM=self.BRAM + other.BRAM,
            URAM=self.URAM + other.URAM,
            DSP=self.DSP + other.DSP,
        )

    def __radd__(self, other):
        # lets sum([Resources, Resources, ...]) work since sum starts with 0
        if other == 0 and not isinstance(other, bool):
            return self
        if isinstance(other, Resources):
            other._check_arch(self)
            return other + self
        return NotImplemented

    def __sub__(self, other):
        if not isinstance(other, Resources):
            return NotImplemented
        self._check_arch(other)
        return Resources(
            architecture=self.architecture,
            FF=self.FF - other.FF,
            LUT=self.LUT - other.LUT,
            BRAM=self.BRAM - other.BRAM,
            URAM=self.URAM - other.URAM,
            DSP=self.DSP - other.DSP,
        )

    def __mul__(self, factor: int) -> "Resources":
        if isinstance(factor, bool) or not isinstance(factor, int):
            return NotImplemented
        if factor < 0:
            raise ValueError("Cannot multiply resources by a negative factor")
        return Resources(
            architecture=self.architecture,
            FF=self.FF * factor,
            LUT=self.LUT * factor,
            BRAM=self.BRAM * factor,
            URAM=self.URAM * factor,
            DSP=self.DSP * factor,
        )

    __rmul__ = __mul__  # allow 3 * Resources

    def to_dict(
        self, enum_as_value: bool = True
    ) -> dict[str, int | str | Architecture]:
        arch = self.architecture.value if enum_as_value else self.architecture
        d: dict[str, int | str | Architecture] = {"architecture": arch}
        for field in RESOURCE_FIELDS:
            d[field] = getattr(self, field)
        return d

    def __str__(self):
        # pretty print
        return (
            f"Resources(architecture={self.architecture}, "
            f"FF={self.FF}, LUT={self.LUT}, BRAM={self.BRAM}, "
            f"URAM={self.URAM}, DSP={self.DSP})"
        )
