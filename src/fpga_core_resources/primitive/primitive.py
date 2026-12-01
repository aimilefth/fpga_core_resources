import copy
from abc import ABC, abstractmethod
from typing import Any

from ..resources.resources import Architecture, Resources


class Primitive(ABC):
    """
    Base class for any FPGA primitive model.
    Subclasses must fill in self._resources inside self._calculate_resources().
    They can also extend self._properties with primitive-specific info
    (bitwidths, depths, parallelism, etc.).
    """

    def __init__(self, architecture: Architecture):
        # subclasses MUST set all needed fields before calling super().__init__
        self._architecture: Architecture = architecture
        self._properties: dict[str, Any] = {}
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
        Return a deep copy of the properties dict so callers
        don’t accidentally mutate our internal dict.
        """
        return copy.deepcopy(self._properties)

    @abstractmethod
    def _calculate_resources(
        self,
    ):
        raise NotImplementedError(
            f"{self.__class__.__name__}._calculate_resources() must set self._resources"
        )

    def _generate_base_properties(
        self,
    ) -> None:
        self._properties.update(
            {
                "architecture": self._architecture.value,
                "primitive_type": self.__class__.__name__,
                "resources": self._resources.to_dict(),
            }
        )

    @abstractmethod
    def _generate_subclass_properties(
        self,
    ) -> None:
        raise NotImplementedError(
            f"{self.__class__.__name__}._generate_subclass_properties() is not implemented"
        )
