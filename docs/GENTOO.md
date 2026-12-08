# Building RustingStrata on Gentoo Linux (NVIDIA Volta)

This guide targets amd64 Gentoo and Tesla V100 (SM 7.0), including the SXM2 16 GiB variant. It builds the fork from source rather than installing an upstream release binary.

**Validation status:** source requirements checked against RustingStrata 1.6.1. A V100-SXM2-16GB on Gentoo was enumerated by driver 580.178.04 on 2026-12-08, with PCIe 3.0 x16 and 16145 MiB free. The complete Gentoo build/inference procedure has not yet been hardware-validated. The original launch error is unknown. See [V100-results.md](V100-results.md) for upstream hardware results on a different Linux distribution and a 32 GiB card.

## 1. Check the existing environment

Run as a normal user:

```sh
cat /etc/os-release
uname -r
nvidia-smi
rustc --version
cargo --version
gcc --version
nvcc --version
ldconfig -p | grep -E 'libcuda|libnvrtc'
find /opt /usr/lib64 /usr/lib -name 'libnvrtc*.so*' 2>/dev/null
free -h
```

Missing nvcc is not fatal. The CUDA backend dynamically loads the driver and NVRTC; it does not need nvcc to build the Rust executable.

Keep a working NVIDIA 580-series driver. Volta requires the proprietary kernel module, not the open GPU kernel module. If nvidia-smi fails, resolve the driver/kernel issue first using the [Gentoo NVIDIA guide](https://wiki.gentoo.org/wiki/NVIDIA/nvidia-drivers).

The CUDA Version 13.0 displayed by nvidia-smi is a driver capability, not the installed toolkit version. NVRTC 13 cannot compile SM 7.0. Use NVRTC 12.x (12.9 recommended); the 580 driver can run its generated cubins.

## 2. Install build dependencies

Review the Portage plan before accepting changes:

```sh
sudo emerge --ask dev-vcs/git dev-lang/rust-bin dev-build/pkgconf
rustc --version
cargo --version
cc --version
```

Rust 1.95 or newer is required by Cargo.toml (edition 2024 and match guards). Use an existing compatible Rust installation if available. A working C compiler/linker and standard development environment are required for native dependencies. If Portage offers an older Rust, select an appropriate newer version according to the local profile or use rustup from https://rustup.rs/ as a normal user.

## 3. Obtain NVRTC 12.9

Skip installation if a working NVRTC 12.x is already available. Check the [Gentoo CUDA package](https://packages.gentoo.org/packages/dev-util/nvidia-cuda-toolkit) and the local Portage tree:

```sh
emerge --search nvidia-cuda-toolkit
sudo emerge --pretend --verbose '=dev-util/nvidia-cuda-toolkit-12.9*'
```

Select an available 12.9 release. For example, if 12.9.2 exists in the local tree:

```sh
sudo emerge --ask =dev-util/nvidia-cuda-toolkit-12.9.2
```

If Portage requires keyword or license acceptance, review its exact proposed entries and add them only for the chosen version to package.accept_keywords and package.license (these may be files or directories). Do not globally unmask unstable packages or accept all licenses. Do not replace a working CUDA 13 installation used by other applications without reviewing dependencies.

Alternatively use the official NVIDIA CUDA 12.9 NVRTC redistributable from https://developer.download.nvidia.com/compute/cuda/redist/ (select linux-x86_64 and verify the archive against the official redistribution manifest). Extract the complete NVRTC component, including builtins and symlinks, into a user-owned directory. This avoids replacing the system toolkit.

Locate the library:

```sh
find /opt /usr/lib64 /usr/lib "$HOME/.local/opt" -name 'libnvrtc.so.12*' 2>/dev/null
```

Set the actual absolute path. Example only (adjust to the installed location):

```sh
export STRATA_NVRTC=/opt/cuda/lib64/libnvrtc.so.12
export LD_LIBRARY_PATH="$(dirname "$STRATA_NVRTC")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -r "$STRATA_NVRTC"
ldd "$STRATA_NVRTC"
```

Resolve any missing dependencies before proceeding. Keep the matching NVRTC builtins in the same library directory. Use the same environment for every run. Do not point STRATA_NVRTC to a CUDA 13 library.

## 4. Clone and build

Use the main branch for the initial Volta baseline, not the experimental Pascal branch.

```sh
mkdir -p ~/src
cd ~/src
git clone --branch main https://github.com/DAIRN-Universe/RustingStrata.git
cd RustingStrata
git rev-parse HEAD
cargo build --release --locked --bin rustingstrata -j 4
./target/release/rustingstrata --version
ldd ./target/release/rustingstrata
```

If the repository is already cloned, use that checkout after checking git status and branch. Reduce -j if RAM is limited. Do not build as root.

## 5. Install locally

```sh
mkdir -p ~/.local/bin
install -m 755 target/release/rustingstrata ~/.local/bin/rustingstrata
export PATH="$HOME/.local/bin:$PATH"
rustingstrata --version
```

Persist PATH and the verified NVRTC environment in the appropriate shell startup file if desired. Avoid the self-update command when testing a pinned fork build, since it can replace the executable.

## 6. First CUDA inference

Use a small supported GGUF already present on the machine. The following example assumes a Ternary Bonsai 2B Q2_0 file at the stated path; substitute your actual file.

```bash
set -o pipefail
rustingstrata generate \
  --model "$HOME/models/Ternary-Bonsai-2-2B-Q2_0.gguf" \
  --gpu --backend cuda --device 0 --ctx 2048 \
  --prompt "The capital of Kazakhstan is" --temp 0 -n 32 \
  2>&1 | tee "$HOME/rustingstrata-v100.log"
```

Explicit CUDA selection avoids confusing a Vulkan fallback with successful CUDA execution. The first run compiles and caches kernels for SM 7.0. Verify the backend/device in the log, successful generation and exit status; do not use generated text alone as a numerical parity test.

Before sustained benchmarks check cooling:

```sh
nvidia-smi -q -d TEMPERATURE,POWER,CLOCK
nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu --format=csv -l 1
```

SXM2 modules require appropriate cooling and power. The observed Gentoo device had historical thermal slowdown counters; no thermal slowdown was active in the supplied snapshot. Stop testing if cooling is inadequate or errors occur.

## 7. Troubleshooting

| Symptom | Check |
|---|---|
| nvidia-smi fails | Kernel module, driver/kernel compatibility |
| Rust version error | Rust >= 1.95 |
| NVRTC not found | STRATA_NVRTC, library dependencies |
| Unsupported GPU architecture / invalid architecture option | NVRTC 12.x rather than 13.x |
| Missing NVRTC builtins | Complete matching NVRTC component |
| CUDA driver mismatch | Kernel module and userspace driver versions |
| Out of memory | Smaller model/context; inspect free VRAM |
| Illegal access, Xid, device lost | Stop and collect logs; do not bypass guards |

For a reproducible report include the Git commit, exact build command, Gentoo/kernel versions, Rust version, NVIDIA driver, actual NVRTC version/path, model name/quantization, context size and full error log. Check kernel messages for NVIDIA Xid errors (administrator access may be needed). Redact serial numbers, UUIDs and unrelated personal information before publishing logs.

## References

- [Project README](../README.md)
- [CUDA NVRTC loader](../src/cuda/nvrtc.rs)
- [V100 hardware results](V100-results.md)
- [Gentoo NVIDIA drivers](https://packages.gentoo.org/packages/x11-drivers/nvidia-drivers)
- [Gentoo CUDA toolkit](https://packages.gentoo.org/packages/dev-util/nvidia-cuda-toolkit)
- [Gentoo Rust binary package](https://packages.gentoo.org/packages/dev-lang/rust-bin)

This guide is documentation only. No Pascal policy changes or Gentoo-specific source patches are required by the procedure; actual Gentoo validation remains pending.
