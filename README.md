# fpga-core-resources

Estimate FPGA resource usage for HLS-based hardware architectures **without running synthesis**.

This library provides a lightweight, zero-dependency modeling framework that lets you describe a hardware design as a hierarchy of:

* **Resources** (`FF`, `LUT`, `BRAM`, `URAM`, `DSP`) scoped to an FPGA `Architecture`
* **Primitives** (fixed/floating-point MACs, BRAM/URAM FIFOs, BRAM/URAM memories, and PIPO buffers)
* **Kernels** (composite hardware blocks built from primitives, subkernels, and glue-logic overhead)

The goal is to quickly evaluate architectural trade-offs (bitwidths, parallelism, buffering, memory mapping) using deterministic, reusable models before running time-consuming vendor synthesis flows.

---

## Installation

Requires Python 3.10+.

### From GitHub

Using `pip`:

```bash
pip install git+https://github.com/aimilefth/fpga_core_resources.git
```

Using `uv`:

```bash
uv add git+https://github.com/aimilefth/fpga_core_resources.git
```

### Local editable install (development)

```bash
git clone https://github.com/aimilefth/fpga_core_resources.git
cd fpga_core_resources
uv sync
```

Or with standard `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

## Quickstart

```python
from fpga_core_resources import Architecture, FIFOBram, MACFixed

mac = MACFixed(Architecture.ultrascale, a_bits=16, b_bits=16)
print(mac.resources)
print(mac.properties)

fifo = FIFOBram(Architecture.versal, bitwidth=100, depth=1024)
print(fifo.resources)
print(fifo.properties["efficiency"])
```

---

## Supported Architectures & Built-in Primitives

### Architectures

Defined in `fpga_core_resources.resources`:

* `Architecture.ultrascale` (`"ultrascale"`)
* `Architecture.versal` (`"versal"`)

Arithmetic between `Resources` objects enforces a matching `Architecture` to prevent mixing estimates from different FPGA families.

### Built-in Primitives

| Primitive | Module | Description |
| --- | --- | --- |
| `MACFixed` | `primitive.arithmetic` | Fixed-point multiply-accumulate mapped to DSP slices (`ultrascale`, `versal`). |
| `MACFloat32` | `primitive.arithmetic` | FP32 multiply-accumulate resource and II model (`ultrascale`, `versal`). |
| `FIFOBram` | `primitive.fifo` | BRAM-backed FIFO (18Kb units) with automatic width-splitting and depth-stacking. |
| `FIFOUram` | `primitive.fifo` | URAM-backed FIFO (288Kb units) with width-splitting and depth-stacking. |
| `RAMBram` | `primitive.memory` | Single-port (`ports=1`) and dual-port (`ports=2`) BRAM memory model. |
| `RAMUram` | `primitive.memory` | Single-port URAM memory model. |
| `PIPOBram` | `primitive.memory` | BRAM-backed ping-pong (PIPO) buffer with power-of-two BRAM rounding. |
| `PIPOUram` | `primitive.memory` | URAM-backed ping-pong (PIPO) buffer with power-of-two URAM rounding. |

> **Note:** On Versal, `FIFOBram` currently models BRAM consumption only; soft-FIFO LUT/FF control overhead is not yet modeled.

All public classes are re-exported directly from `fpga_core_resources`.

---

## Core Abstractions

### 1. `Resources`

An immutable (`frozen=True, slots=True`) dataclass tracking `FF`, `LUT`, `BRAM`, `URAM`, and `DSP` counts for a specific `Architecture`:

* Addition (`a + b`) and `sum([...])` aggregation
* Subtraction (`a - b`, raising `ValueError` if any field becomes negative)
* Integer scaling (`a * n` / `n * a`, rejecting negatives and `bool`)
* `Resources.zero(arch)` constructor and `.to_dict()` serialization

### 2. `Primitive`

Base class for atomic FPGA building blocks. Each instance exposes:

* `.resources -> Resources`
* `.architecture -> Architecture`
* `.properties -> dict[str, Any]` (deep copy with architecture, primitive type, resources, and model-specific metadata)

#### Adding a custom `Primitive`

1. Subclass `Primitive`.
2. Set and validate configuration fields **before** calling `super().__init__(architecture)`.
3. Implement `_calculate_resources()` (setting `self._resources`) and `_generate_subclass_properties()` (updating `self._properties`).

```python
from fpga_core_resources import Architecture, Primitive, Resources


class MyPrimitive(Primitive):
    def __init__(self, architecture: Architecture, *, my_param: int):
        self.my_param = my_param
        super().__init__(architecture)

    def _calculate_resources(self) -> None:
        self._resources = Resources(
            architecture=self._architecture,
            FF=self.my_param * 2,
            LUT=self.my_param,
            BRAM=0,
            URAM=0,
            DSP=0,
        )

    def _generate_subclass_properties(self) -> None:
        self._properties.update({"my_param": self.my_param})
```

### 3. `Kernel`, `PrimitiveUse`, and `KernelUse`

`Kernel` models a composite hardware block by aggregating:

* **Primitives** (`dict[str, PrimitiveUse]`)
* **Subkernels** (`dict[str, KernelUse]`)
* **Kernel-specific overhead** (`self._kernel_specific_resources`)

Calling `.resources` returns the aggregated `Resources`, and `.properties` returns a deep-copied structured explanation tree suitable for JSON export, tables, or diffing across configurations.

#### Adding a custom `Kernel`

```python
from fpga_core_resources import (
    Architecture,
    Kernel,
    KernelUse,
    MACFixed,
    PrimitiveUse,
    Resources,
)


class MyKernel(Kernel):
    def __init__(self, architecture: Architecture, *, n: int, a_bits: int, b_bits: int):
        self.n = n
        self.a_bits = a_bits
        self.b_bits = b_bits
        super().__init__(architecture)

    def _calculate_subkernels(self) -> None:
        self._subkernels: dict[str, KernelUse] = {}

    def _calculate_primitives(self) -> None:
        mac = MACFixed(self._architecture, self.a_bits, self.b_bits)
        self._primitives = {
            "mac_array": PrimitiveUse(mac, count=self.n),
        }

    def _calculate_kernel_specific_resources(self) -> None:
        self._kernel_specific_resources = Resources.zero(self._architecture)

    def _generate_subclass_properties(self) -> None:
        self._properties.update(
            {
                "n": self.n,
                "a_bits": self.a_bits,
                "b_bits": self.b_bits,
            }
        )
```

---

## Repository Layout

```text
src/
  fpga_core_resources/
    __init__.py          # Public API exports and __version__
    py.typed             # PEP 561 typing marker
    resources/           # Architecture + Resources definitions
    primitive/           # Primitive base class + arithmetic, FIFO, memory models
    kernel/              # Kernel base class + aggregation logic
tests/                   # pytest unit test suite
.github/workflows/ci.yml # Lint, type-check, test matrix, and build CI
pyproject.toml           # Packaging and tooling configuration
uv_tool_checks.sh        # Local format / lint / type-check helper
```

---

## Development

Run the test suite:

```bash
uv run pytest
```

Run formatting, linting, and type checks:

```bash
./uv_tool_checks.sh
```

Build source distribution and wheel:

```bash
uv build
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
