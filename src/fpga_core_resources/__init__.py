from importlib.metadata import PackageNotFoundError, version

from .kernel import Kernel, KernelUse, PrimitiveUse
from .primitive import (
    FIFOBram,
    FIFOUram,
    MACFixed,
    MACFloat32,
    PIPOBram,
    PIPOUram,
    Primitive,
    RAMBram,
    RAMUram,
)
from .resources import RESOURCE_FIELDS, Architecture, Resources

try:
    __version__ = version("fpga-core-resources")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "__version__",
    "RESOURCE_FIELDS",
    "Architecture",
    "Resources",
    "Primitive",
    "MACFixed",
    "MACFloat32",
    "FIFOBram",
    "FIFOUram",
    "RAMBram",
    "RAMUram",
    "PIPOBram",
    "PIPOUram",
    "Kernel",
    "KernelUse",
    "PrimitiveUse",
]
