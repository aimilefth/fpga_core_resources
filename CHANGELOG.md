# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-01

### Added
- Core `Architecture` (`ultrascale`, `versal`) and immutable `Resources` dataclass (`FF`, `LUT`, `BRAM`, `URAM`, `DSP`).
- `Primitive` base class and built-in primitives:
  - Arithmetic: `MACFixed`, `MACFloat32`
  - FIFOs: `FIFOBram`, `FIFOUram`
  - Memories: `RAMBram`, `RAMUram`, `PIPOBram`, `PIPOUram`
- `Kernel`, `PrimitiveUse`, and `KernelUse` for hierarchical resource aggregation and deep-copied `.properties` breakdown trees.
- Standard `src/` packaging layout, PEP 561 `py.typed` marker, public top-level exports, and GitHub Actions CI.
