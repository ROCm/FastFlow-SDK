# Install

## Requirements

| | |
| --- | --- |
| Operating system | Linux or Windows, x86_64. On Windows use native PowerShell; WSL is not supported. |
| NPU | AMD Ryzen AI with an XDNA2 (NPU2) NPU. See [Hardware and drivers](reference/hardware.md). |
| Driver | The `amdxdna` driver on Linux, the AMD NPU driver on Windows. Each release lists the versions it was qualified on. |
| Python | 3.12, 3.13, or 3.14. The standalone archive needs no Python. |

## Python wheels

Releases are on [PyPI](https://pypi.org/project/fastflow-sdk/) as one
`fastflow-sdk` wheel per platform. Create a virtual environment and activate it
before every command below:

--8<-- "README.md:venv"

Install the latest release:

--8<-- "README.md:pip-install"

To install one release, pin its version, `"fastflow-sdk==<version>"`, with a
version from the [Release notes](releases.md).

The wheel contains these parts of the SDK:

| Part | Provides |
| --- | --- |
| FastFlowLM | `flm` and the model registry |
| Runtime | `fastflow`, the HRX runtime library, and the `fastflow_sdk_runtime` Python helpers |
| Compiler | iron-tools: `aie.iron`, `aiecc`, `aie-opt`, Peano |
| Operators | the IRON operator library, `iron.operators` |
| Qualification | `fastflow qualify`, for validating a release on a machine. See [Model qualification](qualification.md). |

### Development builds

--8<-- "README.md:dev-builds"

A development build's packages are `fastflow-sdk-fastflowlm`,
`fastflow-sdk-runtime`, `fastflow-sdk-compiler`, `fastflow-sdk-ops`, and the
optional `fastflow-sdk-qualification`. You can also install one alone; the
runtime and FastFlowLM alone need Python 3.11 or newer.

### If pip finds no matching distribution {#no-matching-distribution}

```text
ERROR: Could not find a version that satisfies the requirement fastflow-sdk (from versions: none)
ERROR: No matching distribution found for fastflow-sdk
```

The package exists, but none of its wheels fits the Python that runs pip.
Check that interpreter from inside the virtual environment:

```bash
python -c "import platform, sys; print(sys.version, platform.machine())"
```

The wheels need:

- Python 3.12, 3.13, or 3.14. pip may also print `Ignored the following
  versions that require a different python version`. Create the virtual
  environment again with a supported Python, as shown above.
- 64-bit x86 Python: `platform.machine()` prints `AMD64` on Windows or
  `x86_64` on Linux. A 32-bit or ARM64 Python on Windows finds no wheel.
- Linux with glibc 2.28 or newer (`ldd --version` shows it), or Windows.

## Verify the install

--8<-- "README.md:validate"

The SDK installs two commands. `fastflow` checks the NPU, driver, and HRX
runtime; `flm` is FastFlowLM, which lists, runs, and serves models.

`fastflow doctor` and `fastflow self-test` exit 0 when everything passes, and
their last line says whether every check passed. Add `--verbose` to also print
the device and driver details, or `--json` for the full report.
`flm run` downloads the model on first use and needs access to Hugging Face;
type `/bye` to leave the chat. If a check fails, look it up in
[Troubleshooting](reference/troubleshooting.md). After installing or changing a
driver, reboot before you debug further.

## Standalone archive

Each release also has a relocatable FastFlowLM and HRX archive,
`fastflow-sdk-windows-x86_64.zip` or `fastflow-sdk-linux-x86_64.tar.zst`. It
runs models without Python but cannot compile NPU programs.

--8<-- "README.md:archive"

## Upgrade

Add `--upgrade` to the install command:

```bash
python -m pip install --upgrade fastflow-sdk
```

For a development build, add `--upgrade` to its install command instead.
`fastflow-sdk` pins each of its packages to its own version, so they move to
the new build together.

## Moving the virtual environment {#move-venv}

Do not move or rename the virtual environment directory. pip writes the
environment's absolute path into the `fastflow` and `flm` launchers, so after a
move they fail, on Windows often without printing an error. Create a new
environment at the new location and install again instead. Until then,
`python -m fastflow_sdk_runtime` and `python -m fastflow_sdk_fastflowlm` run
`fastflow` and `flm` from the moved environment. The
[standalone archive](#standalone-archive) has no launchers and can be moved.

To build the SDK yourself instead, see [Build from source](build-from-source.md).
