# FastFlow SDK

FastFlow SDK is a new software stack that brings together emerging capabilities,
tools, and runtimes for developing custom GenAI applications for AMD XDNA Neural
Processing Engines (NPUs).

**Documentation:** [rocm.github.io/FastFlow-SDK](https://rocm.github.io/FastFlow-SDK/),
with [`llms.txt`](https://rocm.github.io/FastFlow-SDK/llms.txt) for coding agents.

> [!IMPORTANT]
> **This is an early-access release** that enables developers to experiment with
> the iron-tools compiler stack for custom model development and run
> out-of-the-box FastFlowLM models on AMD Ryzen AI XDNA2 NPUs using the new HRX
> runtime. Interfaces, packages, models, and supported
> hardware or driver combinations can change between snapshots. Install
> releases from PyPI with `pip install fastflow-sdk`; each
> [GitHub Release](https://github.com/ROCm/FastFlow-SDK/releases) lists the
> driver versions validated with that build.

> [!TIP]
> For a higher-level application-serving experience, use [Lemonade Server](https://lemonade-server.ai/),
> which provides a validated FastFlowLM integration.

It consists of:

- **FastFlowLM** (Fast Flow Language Models): NPU-optimized language-model
  inference
- **HRX** (HIP Runtime Extended): a runtime that executes NPU applications
- **iron-tools**: a programming framework and compiler for the AI Engine
  (AIE) array, formerly MLIR-AIE. Its Python API for writing NPU designs is
  also called IRON (`aie.iron`).
- **IRON operator library**: machine-learning operators built with
  *iron-tools*, imported as `iron.operators`. Its source is
  [amd/IRON](https://github.com/amd/IRON), also called iron-ops.

The SDK installs two commands:

- `fastflow` checks and configures the NPU runtime: `fastflow doctor`,
  `fastflow self-test`, `fastflow probe`, and `fastflow powermode`.
- `flm` is FastFlowLM's command for models: `flm list`, `flm run`, and
  `flm serve`.

Building from this repository also pulls additional
subproject requirements; each subproject has more details. See
[CONTRIBUTING.md](CONTRIBUTING.md) if you want to change the stack.

### Key terms

The [glossary](docs/glossary.md) maps the names these parts go by across AMD
and upstream projects.

- **XDNA2 / NPU2**: the AMD Ryzen™ AI NPU generation targeted by this release.
- **HRX**: the runtime layer that loads and dispatches NPU applications.
- **AIE**: AMD's AI Engine array, the programmable compute fabric targeted by
  *iron-tools*.
- **PDI**: the programmable device image extracted from a compiled design and
  loaded by the NPU runtime.
- **Peano**: the LLVM-based AIE compiler toolchain used to generate device code.

## Intended audience

This early-access release enables developers to use hands-on utilities for
custom application development with the `iron-tools` compiler stack, run FastFlowLM
models on AMD Ryzen AI XDNA2 NPUs using the HRX runtime, and validate the NPU
runtime with `fastflow`.

## Supported models

Each release includes a registry of FastFlowLM models validated for that build.
Run `flm list` after installation to see the models available in your release.

The examples use `qwen3:0.6b` because it is the smallest recommended model for
verifying NPU inference.

For the complete model catalog, see the
[FastFlowLM model documentation](https://fastflowlm.com/docs/models/).

## Supported platforms

This early-access release targets **Linux and Windows** on **x86_64**, with
**AMD Ryzen AI NPUs that implement XDNA2 (NPU2)**. Windows instructions are
native PowerShell; WSL is not the supported Windows path.

Validated NPU driver versions are listed in each GitHub release. After
installing or changing a driver, run `fastflow self-test`. If that fails,
reboot and retry; a hot package switch can occasionally leave the device
unhealthy even when the OS reports the new driver as installed.
`fastflow probe` and `fastflow doctor` report the active driver, firmware, NPU
power mode where supported, and runtime health. `fastflow powermode` reports the
current mode. Use `fastflow powermode <mode>` to change it. Power-mode changes
may require elevated privileges depending on the installed driver.

Runtime and FastFlowLM Python wheels require Python 3.11 or newer. Compiler
wheels require Python 3.12, 3.13, or 3.14. The standalone FastFlowLM/HRX
archives do not require Python.

## Getting started

- [I want to **install a release** and run models.](#install-a-release-and-run-models)
- [I want to **replace Gemma 4 GEMM and dequant with IRON**.](docs/examples/iron-gemma4-gemm-dequant.md)
- [I want to **compile and serve the IRON Gemma 4 example**.](docs/examples/iron-gemma4.md)
- [I want to **develop my own models** and applications.](#develop-your-own-models-and-applications-using-iron-tools)
- [I want to **build FastFlow SDK from source**.](docs/build-from-source.md)

## Install a release and run models

You can either download and unpack binaries from a
[GitHub Release](https://github.com/ROCm/FastFlow-SDK/releases) directly,
or install everything into a Python virtual environment. The latter path is
required if you plan to develop your own applications.

### Option A: Standalone archive

Each release includes a relocatable FastFlowLM + HRX archive:

- Windows: `fastflow-sdk-windows-x86_64.zip`
- Linux: `fastflow-sdk-linux-x86_64.tar.zst`

Extract it and run the binaries from the archive root (`bin/flm` and
`bin/fastflow`):

<!-- --8<-- [start:archive] -->
```powershell
# Windows
Expand-Archive .\fastflow-sdk-windows-x86_64.zip -DestinationPath .
cd .\fastflow-sdk-windows-x86_64
.\bin\fastflow.exe version
.\bin\fastflow.exe probe --json
.\bin\fastflow.exe doctor
.\bin\fastflow.exe self-test
.\bin\flm.exe list
.\bin\flm.exe run qwen3:0.6b
```

```bash
# Linux
tar --zstd -xf fastflow-sdk-linux-x86_64.tar.zst
cd fastflow-sdk-linux-x86_64
./bin/fastflow version
./bin/fastflow probe --json
./bin/fastflow doctor
./bin/fastflow self-test
./bin/flm list
./bin/flm run qwen3:0.6b
```
<!-- --8<-- [end:archive] -->

`fastflow self-test` also dispatches a packaged NPU2 fixture. The first
`flm run` downloads model assets and needs Hugging Face access.
Inside the interactive `flm run` prompt, use `/bye` to exit. `flm list` shows
the models included in that build.

The archive cannot compile NPU programs; use the wheels in Option B for that.

### Option B: Python wheels

Releases are on PyPI as `fastflow-sdk`, one wheel per platform with
everything: FastFlowLM, the HRX runtime, the *iron-tools* compiler, the IRON
operator library, and `fastflow qualify`.

Install Python and create a virtual environment. Activate the environment
before every command below:

<!-- --8<-- [start:venv] -->
```powershell
# Windows
winget install --exact --id Python.Python.3.12
py -3.12 -m venv $HOME\fastflow
& $HOME\fastflow\Scripts\Activate.ps1
```

```bash
# Linux
sudo apt-get install -y python3.12 python3.12-venv
python3.12 -m venv ~/fastflow
source ~/fastflow/bin/activate
```
<!-- --8<-- [end:venv] -->

Install the latest release:

<!-- --8<-- [start:pip-install] -->
```bash
python -m pip install fastflow-sdk
```
<!-- --8<-- [end:pip-install] -->

To install a specific release, pin its version, for example
`"fastflow-sdk==0.1.0"`. The version is the release tag without the
`fastflow-sdk-v` prefix.

<!-- --8<-- [start:dev-builds] -->
Development builds are published on
[GitHub Releases](https://github.com/ROCm/FastFlow-SDK/releases) between
releases, not on PyPI. Install them from the FastFlow SDK package index:

```bash
python -m pip install --pre --only-binary=:all: --extra-index-url https://rocm.github.io/FastFlow-SDK/simple fastflow-sdk
```

Pin `"fastflow-sdk==<version>"` to install one development build. They install
the SDK as separate packages, such as `fastflow-sdk-runtime` and
`fastflow-sdk-fastflowlm`, instead of the single PyPI wheel. Use a new virtual
environment to switch between a release and a development build.
<!-- --8<-- [end:dev-builds] -->

To validate the runtime, use the following commands:

<!-- --8<-- [start:validate] -->
```bash
fastflow version
fastflow probe --json
fastflow doctor
fastflow self-test
flm list
flm run qwen3:0.6b
```
<!-- --8<-- [end:validate] -->

To compile your own NPU programs with the installed compiler, see
[Develop your own models and applications](#develop-your-own-models-and-applications-using-iron-tools).

See [native runtime CLI](docs/runtime-cli.md) for `fastflow` commands.

## Develop your own models and applications using *iron-tools*

*iron-tools* provides programming abstractions and a compiler toolchain that
targets the AI Engine (AIE) array in the AMD NPU. *FastFlowLM* was built using
*iron-tools*.

> [!NOTE]
> *iron-tools* is currently undergoing renaming from its old name, MLIR-AIE,
> so you might see references to both of these terms. They mean the same
> thing.

`iron-tools` ships as a vendored part of FastFlow SDK in the `fastflow-sdk-compiler`
package and needs Python 3.12, 3.13, or 3.14. The `fastflow-sdk` install in
[Option B](#option-b-python-wheels) already includes it, together with the
runtime that dispatches designs on the NPU and the IRON operator library
(`from iron.operators import ElementwiseAdd`).

If you need bleeding-edge `iron-tools` features, you may also choose to install
directly from the [upstream repository](https://github.com/Xilinx/mlir-aie)
instead of the vendored `fastflow-sdk-compiler` package; see instructions there.

### Hello world example

[examples/hello_npu.py](examples/hello_npu.py) contains a small IRON JIT example
program that we can compile for the NPU using `iron-tools`. It copies a buffer
DDR -> MemTile -> DDR: pure DMA, no compute kernel.

After installing `fastflow-sdk`, clone or download this repository and run:

```bash
python examples/hello_npu.py
# PASS: 4096 int32 elements copied through the NPU
```

### Learn the programming model

- **[MLIR-AIE programming guide](https://xilinx.github.io/mlir-aie/dev/)** --
  the iron-tools tutorial series.
- **[MLIR-AIE programming examples](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples)** --
  designs from `passthrough_kernel` up to matrix multiplication.

Both assume an MLIR-AIE source checkout with Makefiles and XRT. The
`fastflow-sdk-compiler` wheel already gives you the toolchain, and the runtime here
is HRX, so read the IRON design code and skip their setup steps.

To build FastFlow SDK from this checkout instead of installing a release, follow
the [build from source guide](docs/build-from-source.md). It covers the runtime,
FastFlowLM, compiler stack, platform prerequisites, packaging, and tests.

## Known limitations

- **Preemption:** FastFlowLM contains opt-in support for inserting NPU
  preemption points, but it is disabled by default. The native HRX/XADX flow
  does not yet support or validate the required preemption save/restore
  payloads end-to-end, so FastFlowLM preemption must remain disabled when using
  this flow.
- **`load_pdi` and control scratchpad:** the `xclbin` and instruction-stream
  path (`@iron.jit`) does not carry standalone PDIs, `load_pdi` relocations, or
  scratchpad parameter metadata, so its sequences cannot use `load_pdi` or
  `ScratchpadParameter`. An `iron.Graph` compiled to a full ELF carries them.
  Running one needs NPU firmware 1.0.20.31 or later on Linux. On Windows it
  needs NPU driver 32.0.20101.3760 or later, or 32.0.203.376 or later on the
  32.0.203 line; 32.0.203.329 and older refuse it.

## Additional documentation

- [Native runtime CLI](docs/runtime-cli.md): `fastflow version`, `probe`,
  `doctor`, `self-test`, and `powermode`
- [IRON Gemma 4 GEMM/dequant](docs/examples/iron-gemma4-gemm-dequant.md): replace
  FastFlowLM projection GEMMs and runtime dequantization with IRON
- [IRON Gemma 4 E2E](docs/examples/iron-gemma4.md): compile packaged or local IRON
  operators and serve the replacement FastFlowLM engine
- [examples/hello_npu.py](examples/hello_npu.py): compiler/JIT smoke test
  and the smallest complete iron-tools design
- iron-tools programming:
  [guide](https://xilinx.github.io/mlir-aie/dev/) and
  [examples](https://github.com/Xilinx/mlir-aie/tree/main/programming_examples)
- [Model qualification](docs/qualification.md): optional `fastflow qualify`
  profiles and evidence bundles for validating releases
- [Third-party notices](docs/third-party-notices.md)
- [Contributing](CONTRIBUTING.md)

## License

This repository is licensed under the [MIT License](LICENSE).

Please file issues in this repository. See [SECURITY.md](SECURITY.md) to
report a vulnerability. This is an early snapshot, so expect breaking
changes between releases.
