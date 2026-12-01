import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..primitive.primitive import Primitive
from ..resources.resources import Architecture, Resources


@dataclass(frozen=True)
class PrimitiveUse:
    primitive: Primitive
    count: int = 1

    def __post_init__(self) -> None:
        # bool is a subclass of int; reject it for clarity
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise TypeError(f"count must be an int, got {type(self.count).__name__}")
        if self.count < 0:
            raise ValueError(f"count must be >= 0, got {self.count}")

    @property
    def resources(self) -> Resources:
        return self.primitive.resources * self.count


@dataclass(frozen=True)
class KernelUse:
    kernel: "Kernel"  # forward ref
    count: int = 1

    def __post_init__(self) -> None:
        # bool is a subclass of int; reject it for clarity
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise TypeError(f"count must be an int, got {type(self.count).__name__}")
        if self.count < 0:
            raise ValueError(f"count must be >= 0, got {self.count}")

    @property
    def resources(self) -> Resources:
        # assume subkernel has been (or can be) calculated
        return self.kernel.resources * self.count


class Kernel(ABC):
    """
    A kernel aggregates many primitive instances + optional subkernels + kernel-specific overhead.
    Subclasses should populate `self._primitives`, `self._subkernels`, and
    `self._kernel_specific_resources` via the abstract hook methods before
    `super().__init__(architecture)` runs `self._calculate_resources()`.
    """

    def __init__(self, architecture: Architecture):
        # subclasses MUST set all needed fields before calling super().__init__
        self._architecture: Architecture = architecture
        self._primitives: dict[str, PrimitiveUse] = {}
        self._subkernels: dict[str, KernelUse] = {}
        self._properties: dict[str, Any] = {}
        self._kernel_specific_resources: Resources
        self._resources: Resources
        self._calculate_resources()
        self._generate_base_properties()
        self._generate_subclass_properties()

    @property
    def resources(self) -> Resources:
        return self._resources

    @property
    def architecture(self) -> Architecture:
        return self._architecture

    @property
    def properties(self) -> dict[str, Any]:
        """
        Return a deep copy so external code can't mutate our internal tree.
        """
        return copy.deepcopy(self._properties)

    @abstractmethod
    def _calculate_primitives(self) -> None:
        """
        Subclasses should populate self._primitives with
        {name: PrimitiveUse(...), ...}
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}._calculate_primitives() must set self._primitives"
        )

    @abstractmethod
    def _calculate_subkernels(self) -> None:
        """
        Subclasses should populate self._subkernels with
        {name: KernelUse(...)}
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}._calculate_subkernels() must set self._subkernels"
        )

    @abstractmethod
    def _calculate_kernel_specific_resources(self) -> None:
        """
        Subclasses should set self._kernel_specific_resources to a Resources(...)
        describing extra resources that are not part of the primitives.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}._calculate_kernel_specific_resources() must set self._kernel_specific_resources"
        )

    def _calculate_resources(self) -> None:
        """
        Sum primitive resources + subkernel resources + kernel-specific resources.
        """
        # Let subclasses populate the parts
        self._calculate_subkernels()
        self._calculate_primitives()
        self._calculate_kernel_specific_resources()

        primitive_sum = sum(
            (p_use.resources for p_use in self._primitives.values()),
            Resources.zero(self._architecture),
        )
        subkernel_sum = sum(
            (k_use.resources for k_use in self._subkernels.values()),
            Resources.zero(self._architecture),
        )

        self._resources = (
            primitive_sum + subkernel_sum + self._kernel_specific_resources
        )

    def _generate_base_properties(
        self,
    ) -> None:
        self._properties.update(
            {
                "architecture": self._architecture.value,
                "kernel_type": self.__class__.__name__,
                "kernel_specific_resources": self._kernel_specific_resources.to_dict(),
                "resources": self._resources.to_dict(),
                "primitives": {
                    name: {
                        "count": p_use.count,
                        "primitive_type": p_use.primitive.__class__.__name__,
                        "properties": p_use.primitive.properties,
                        "resources": p_use.resources.to_dict(),
                    }
                    for name, p_use in self._primitives.items()
                },
                "subkernels": {
                    name: {
                        "count": k_use.count,
                        "kernel_type": k_use.kernel.__class__.__name__,
                        "properties": k_use.kernel.properties,
                        "resources": k_use.resources.to_dict(),
                    }
                    for name, k_use in self._subkernels.items()
                },
            }
        )

    @abstractmethod
    def _generate_subclass_properties(
        self,
    ) -> None:
        raise NotImplementedError(
            f"{self.__class__.__name__}._generate_subclass_properties is not calculated"
        )
