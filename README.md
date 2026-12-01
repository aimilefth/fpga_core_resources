# LSTM-AE FPGA Resource Utility

Estimate FPGA resource usage for HLS-based hardware architectures **without running synthesis**.

This project provides a small modeling framework that lets you describe a hardware design as a hierarchy of:

* **Resources** (FF/LUT/BRAM/URAM/DSP)
* **Primitives** (MACs, FIFOs, memories, muxes, registers, etc.)
* **Kernels** (composite blocks built from primitives and other sub-kernels)

The goal is to quickly evaluate architectural trade-offs (bitwidths, parallelism, buffering, etc.) using deterministic, reusable models—before you run time-consuming vendor tool flows.

---

## High-level idea

Synthesis is accurate but slow. Instead, this repository implements a resource estimation model:

1. **Primitives** represent “atomic” FPGA building blocks (e.g., a fixed-point MAC mapped to DSP48 blocks).
2. **Kernels** represent composite hardware modules (e.g., LSTM cell, linear layer, encoder/decoder blocks) built from primitives and other kernels.
3. Each object computes and exposes:

   * a `Resources` total
   * a `properties` dictionary that can be exported/serialized to describe how the estimate was formed

This produces both:

* A **total resource estimate** for a top-level kernel
* A **structured explanation tree** (primitives + subkernels + per-block overhead)

---

## Repository layout

```
fpga_resource_core/          # Generic estimation framework
  resources/                 # Resources + Architecture definitions
  primitive/                 # Base Primitive class + primitive models
  kernel/                    # Base Kernel class + aggregation logic
  tests/

main.py                      # Example entry point (currently placeholder)
uv_tool_checks.sh            # Formatting / lint / type-check helper
pyproject.toml               # Packaging metadata
```

### Packages

* `fpga_resource_core`: reusable modeling core (intended to be reused by other accelerators/designs)
* `lstm_ae_resources`: kernels specific to the LSTM-AE architecture (your domain implementation layer)

---

## Core abstractions

### 1) `Architecture`

Located in: `fpga_resource_core/resources/resources.py`

```python
class Architecture(str, Enum):
    ultrascale = "ultrascale"
```

All resources are tied to an `Architecture`. Arithmetic between `Resources` objects enforces a matching architecture to prevent mixing estimates from different FPGA families.

---

### 2) `Resources`

Located in: `fpga_resource_core/resources/resources.py`

A `Resources` object holds the standard FPGA resource counts:

* `FF`: Flip-flops
* `LUT`: Lookup tables
* `BRAM`: Block RAMs
* `URAM`: Ultra RAMs
* `DSP`: DSP slices

It supports:

* Addition (`a + b`) to aggregate resource usage
* Multiplication (`a * n`) to scale resource usage by instance count
* `sum([...], Resources.zero(arch))` patterns via `__radd__`
* `to_dict()` for serialization and reporting

**Important behavior note:** the current implementation rejects negative resources in `__post_init__`. This means subtraction is only valid if the result stays non-negative (otherwise a `ValueError` is raised).

---

### 3) `Primitive`

Located in: `fpga_resource_core/primitive/primitive.py`

A `Primitive` models a basic FPGA building block and is responsible for computing its own `Resources`.

Key API:

* `Primitive.resources -> Resources`
* `Primitive.properties -> Dict[str, Any]`

Lifecycle (in `Primitive.__init__`):

1. Subclass sets its configuration fields (bitwidths, depths, etc.)
2. `super().__init__(architecture)` runs:

   * `_calculate_resources()` (subclass must set `self._resources`)
   * `_generate_base_properties()` (common metadata)
   * `_generate_subclass_properties()` (subclass adds details)

Base properties include:

* architecture
* primitive_type
* resources (as dict)

#### Example: `MACFixed`

Located in: `fpga_resource_core/primitive/arithmetic.py`

`MACFixed` maps operand bitwidths to a DSP usage count using a lookup table (e.g., based on DSP48E2 mode capabilities).

---

### 4) `Kernel`

Located in: `fpga_resource_core/kernel/kernel.py`

A `Kernel` models a composite hardware block. It aggregates:

* **Primitives** (`PrimitiveUse`)
* **Subkernels** (`KernelUse`)
* **Kernel-specific overhead** (extra resources not attributed to primitives/subkernels)

Key API:

* `Kernel.resources -> Resources`
* `Kernel.properties -> Dict[str, Any]` (deep-copied tree)

#### Composition helpers

* `PrimitiveUse(primitive, count)` scales primitive resources by `count`
* `KernelUse(kernel, count)` scales subkernel resources by `count`

#### Lifecycle (in `Kernel.__init__`)

`super().__init__(architecture)` runs:

1. `_calculate_subkernels()` (subclass populates `self._subkernels`)
2. `_calculate_primitives()` (subclass populates `self._primitives`)
3. `_calculate_kernel_specific_resources()` (subclass sets `self._kernel_specific_resources`)
4. `_calculate_resources()` sums everything into `self._resources`
5. `_generate_base_properties()` builds the full explanation tree
6. `_generate_subclass_properties()` lets subclasses add kernel-specific metadata

The resulting `properties` tree includes:

* kernel type, architecture
* kernel-specific overhead resources
* total resources
* per-primitive breakdown (type, count, properties, resources)
* per-subkernel breakdown (type, count, properties, resources)

This is designed for reporting and export (e.g., JSON).

---

## How the classes interlink

A typical top-level estimation flow looks like this:

1. You instantiate a **top-level Kernel** (e.g., `LSTMAutoencoderKernel`).
2. That kernel instantiates its **subkernels** (e.g., encoder/decoder blocks).
3. Each kernel instantiates the **primitives** it uses (e.g., `MACFixed`, FIFO models, memories).
4. Each primitive computes its own `Resources`.
5. Each kernel aggregates:

   * sum(primitives)
   * sum(subkernels)
   * kernel-specific overhead
6. Calling `.resources` gives the total estimate; calling `.properties` returns the full breakdown tree.

---

## Quickstart (current state)

Your `main.py` is currently a placeholder, but you can already instantiate primitives/kernels directly once you add kernels in `lstm_ae_resources`.

### Install (editable)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Example: use an existing primitive

```python
from fpga_resource_core.resources.resources import Architecture
from fpga_resource_core.primitive.arithmetic import MACFixed

mac = MACFixed(Architecture.ultrascale, a_bits=16, b_bits=16)
print(mac.resources)
print(mac.properties)
```

---

## Adding a new Primitive

1. Create a new file under `fpga_resource_core/primitive/` (or an appropriate existing module like `arithmetic.py`, `fifo.py`, `memory.py`).
2. Subclass `Primitive`.
3. In `__init__`, set configuration fields **before** calling `super().__init__(architecture)`.
4. Implement:

   * `_calculate_resources()` → must set `self._resources = Resources(...)`
   * `_generate_subclass_properties()` → add configuration details (depth, width, ports, etc.)

### Template

```python
from fpga_resource_core.primitive.primitive import Primitive
from fpga_resource_core.resources.resources import Resources, Architecture


class MyPrimitive(Primitive):
    def __init__(self, architecture: Architecture, *, my_param: int):
        self.my_param = my_param
        super().__init__(architecture)

    def _calculate_resources(self) -> None:
        # Replace with your model/heuristic
        self._resources = Resources(
            architecture=self._architecture,
            FF=0,
            LUT=0,
            BRAM=0,
            URAM=0,
            DSP=0,
        )

    def _generate_subclass_properties(self) -> None:
        self._properties.update({"my_param": self.my_param})
```

### Guidance / best practices

* Keep `_calculate_resources()` deterministic and side-effect-free.
* Validate parameters early (`__init__`), raise clear `ValueError`s (as `MACFixed` does).
* Put resource mapping logic in one place (tables/heuristics) so it can be audited.
* Always include enough fields in `properties` to explain the estimate later.

---

## Adding a new Kernel (recommended workflow)

Kernel implementations should live in `lstm_ae_resources/` (or another domain package), while reusing `fpga_resource_core`.

1. Create a kernel file under `lstm_ae_resources/<domain>/...py`
2. Subclass `Kernel`
3. In `__init__`, store your parameters **before** calling `super().__init__(architecture)`
4. Implement:

   * `_calculate_subkernels()` → populate `self._subkernels: Dict[str, KernelUse]`
   * `_calculate_primitives()` → populate `self._primitives: Dict[str, PrimitiveUse]`
   * `_calculate_kernel_specific_resources()` → set `self._kernel_specific_resources`
   * `_generate_subclass_properties()` → attach kernel-specific metadata

### Template

```python
from fpga_resource_core.kernel.kernel import Kernel, KernelUse, PrimitiveUse
from fpga_resource_core.resources.resources import Resources, Architecture
from fpga_resource_core.primitive.arithmetic import MACFixed


class MyKernel(Kernel):
    def __init__(self, architecture: Architecture, *, n: int, a_bits: int, b_bits: int):
        self.n = n
        self.a_bits = a_bits
        self.b_bits = b_bits
        super().__init__(architecture)

    def _calculate_subkernels(self) -> None:
        # If no subkernels:
        self._subkernels = {}

    def _calculate_primitives(self) -> None:
        mac = MACFixed(self._architecture, self.a_bits, self.b_bits)
        self._primitives = {
            "mac_array": PrimitiveUse(mac, count=self.n),
        }

    def _calculate_kernel_specific_resources(self) -> None:
        # Overhead not captured by primitives (control FSMs, glue logic, etc.)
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

### Modeling guidance for kernels

* Use primitives for reusable, parameterized blocks (MACs, memories, FIFOs).
* Use kernel-specific resources for “glue logic” you don’t want to over-model as primitives.
* Keep naming stable in `_primitives`/`_subkernels` keys so downstream reporting diffs are meaningful.
* Prefer subkernels when a block is meaningful independently (e.g., “LSTMCell”, “LinearLayer”).

---

## Output and reporting

Every `Kernel` and `Primitive` provides:

* `.resources` → the computed totals
* `.properties` → a dictionary describing what was built and how the resources were computed

`Kernel.properties` returns a **deep copy**, so consumers can safely serialize/mutate the returned dict without affecting internal state.

This is intended to make it easy to:

* export JSON summaries
* generate tables
* compare variants and deltas across configs

---

## Development tooling

`uv_tool_checks.sh` runs formatting + linting + type checks:

```bash
./uv_tool_checks.sh
```

It currently executes:

* `ruff format`
* `ruff check --fix`
* `ty check`

(Ensure you have `uv` / `uvx` available in your environment.)