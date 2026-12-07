#!/usr/bin/env python3
"""Inspect the Lenovo toolchain and compile a standalone Pascal cubin in memory."""

# Uses RustingStrata by Vasyl Trefilov. See docs/pascal/RS01.md and LICENSE.md.

import argparse
import ctypes as c
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[2]
P_INT = c.POINTER(c.c_int)
P_SIZE = c.POINTER(c.c_size_t)
P_HANDLE = c.POINTER(c.c_void_p)
STRING = c.c_char_p
BUFFER = c.POINTER(c.c_char)

# CUdevice_attribute constants from the NVIDIA CUDA Driver API.
CC_MAJOR = 75
CC_MINOR = 76
SHARED_PER_BLOCK = 8
SHARED_PER_SM = 81
SHARED_PER_BLOCK_OPTIN = 97

VERSION_TOOLS = (
    "rustc", "cargo", "gcc", "g++", "ld", "cmake", "ninja", "nvidia-smi",
    "nvcc", "ptxas", "cuobjdump", "nvdisasm", "gdb", "cuda-gdb", "compute-sanitizer",
    "nsys", "nvprof", "ncu", "perf", "llama-cli", "llama-bench", "llama-perplexity",
)


def command(*args):
    print(f"$ {' '.join(args)}", flush=True)
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=15,
                            env={**os.environ, "RUSTUP_AUTO_INSTALL": "0"})
    for output in (result.stdout, result.stderr):
        if output:
            print(output.rstrip())
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited with status {result.returncode}")
    return result.stdout


def probe(label, task, *, required=True):
    try:
        task()
    except (OSError, AttributeError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        status = "FAIL" if required else "UNAVAILABLE"
        print(f"{status} {label}: {error}")
        return not required
    print(f"OK {label}")
    return True


def rust_version(tool):
    with (ROOT / "Cargo.toml").open("rb") as manifest:
        minimum = tomllib.load(manifest)["package"]["rust-version"]
    output = command(tool, "--version")
    match = re.match(rf"{tool}\s+(\d+)\.(\d+)\.(\d+)", output)
    required = tuple(map(int, minimum.split(".")))
    if not match or tuple(map(int, match.groups()[:len(required)])) < required:
        raise RuntimeError(f"checkout requires {tool} >= {minimum}")


def bind(lib, name, *types):
    func = getattr(lib, name)
    func.argtypes = list(types)
    func.restype = c.c_int
    return func


def check(status, operation):
    if status:
        raise RuntimeError(f"{operation} returned {status}")


def inspect_driver(ordinal, arch):
    lib = c.CDLL("libcuda.so.1")
    check(bind(lib, "cuInit", c.c_uint)(0), "cuInit")
    version, count, device = c.c_int(), c.c_int(), c.c_int()
    check(bind(lib, "cuDriverGetVersion", P_INT)(c.byref(version)), "cuDriverGetVersion")
    print(f"CUDA Driver API version: {version.value} (encoded major*1000 + minor*10)")
    check(bind(lib, "cuDeviceGetCount", P_INT)(c.byref(count)), "cuDeviceGetCount")
    print(f"CUDA visible devices: {count.value}")
    if not 0 <= ordinal < count.value:
        raise RuntimeError(f"invalid CUDA device ordinal {ordinal}")
    check(bind(lib, "cuDeviceGet", P_INT, c.c_int)(c.byref(device), ordinal), "cuDeviceGet")
    bus = c.create_string_buffer(32)
    check(bind(lib, "cuDeviceGetPCIBusId", BUFFER, c.c_int, c.c_int)(bus, len(bus), device),
          "cuDeviceGetPCIBusId")
    print(f"CUDA device {ordinal} PCI bus ID: {bus.value.decode()}")
    total = c.c_size_t()
    check(bind(lib, "cuDeviceTotalMem_v2", P_SIZE, c.c_int)(c.byref(total), device),
          "cuDeviceTotalMem_v2")
    print(f"CUDA total VRAM: {total.value} bytes")

    get_attr = bind(lib, "cuDeviceGetAttribute", P_INT, c.c_int, c.c_int)

    def attribute(identifier, name):
        value = c.c_int()
        check(get_attr(c.byref(value), identifier, device), f"cuDeviceGetAttribute({name})")
        return value.value

    major = attribute(CC_MAJOR, "COMPUTE_CAPABILITY_MAJOR")
    minor = attribute(CC_MINOR, "COMPUTE_CAPABILITY_MINOR")
    print(f"CUDA compute capability: {major}.{minor}")
    print(f"Shared memory per block: {attribute(SHARED_PER_BLOCK, 'MAX_SHARED_MEMORY_PER_BLOCK')} bytes")
    print(f"Shared memory per SM: {attribute(SHARED_PER_SM, 'MAX_SHARED_MEMORY_PER_MULTIPROCESSOR')} bytes")
    optin = attribute(SHARED_PER_BLOCK_OPTIN, "MAX_SHARED_MEMORY_PER_BLOCK_OPTIN")
    print(f"Shared memory opt-in per block: {optin} bytes")
    if arch != f"sm_{major}{minor}":
        raise RuntimeError(f"CUDA device {ordinal} is sm_{major}{minor}, requested {arch}")


def load_nvrtc(path):
    if not path or not Path(path).is_absolute():
        raise ValueError("use --nvrtc or STRATA_NVRTC with an absolute path to libnvrtc.so.12")
    path = Path(path).resolve(strict=True)
    print(f"NVRTC library: {path}")
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    lib = c.CDLL(str(path))
    major, minor = c.c_int(), c.c_int()
    check(bind(lib, "nvrtcVersion", P_INT, P_INT)(c.byref(major), c.byref(minor)), "nvrtcVersion")
    print(f"NVRTC version: {major.value}.{minor.value}")
    if major.value != 12:
        raise RuntimeError("this Pascal probe requires NVRTC 12.x")
    return lib


def inspect_tools(nvrtc_path):
    for tool in VERSION_TOOLS:
        executable = shutil.which(tool)
        if executable is None:
            print(f"UNAVAILABLE {tool}: not on PATH")
            continue
        probe(tool, lambda: command(str(Path(executable).absolute()), "--version"), required=False)
    probe("NVRTC version", lambda: load_nvrtc(nvrtc_path), required=False)


def compile_cubin(path, arch, cubin_out):
    lib = load_nvrtc(path)

    program = c.c_void_p()
    create = bind(lib, "nvrtcCreateProgram", P_HANDLE, STRING, STRING, c.c_int,
                  c.POINTER(STRING), c.POINTER(STRING))
    compile_program = bind(lib, "nvrtcCompileProgram", c.c_void_p, c.c_int, c.POINTER(STRING))
    destroy = bind(lib, "nvrtcDestroyProgram", P_HANDLE)
    source = b'extern "C" __global__ void rs01_probe(int* output) { output[0] = 1; }'
    options = (STRING * 2)(f"--gpu-architecture={arch}".encode(), b"-std=c++17")
    print(f"NVRTC compile options: --gpu-architecture={arch} -std=c++17")
    check(create(c.byref(program), source, b"rs01_probe.cu", 0, None, None), "nvrtcCreateProgram")
    try:
        status = compile_program(program, len(options), options)
        size = c.c_size_t()
        check(bind(lib, "nvrtcGetProgramLogSize", c.c_void_p, P_SIZE)(program, c.byref(size)),
              "nvrtcGetProgramLogSize")
        if size.value > 1:
            log = c.create_string_buffer(size.value)
            check(bind(lib, "nvrtcGetProgramLog", c.c_void_p, BUFFER)(program, log), "nvrtcGetProgramLog")
            print(f"NVRTC log:\n{log.value.decode(errors='replace')}")
        check(status, "nvrtcCompileProgram")
        check(bind(lib, "nvrtcGetCUBINSize", c.c_void_p, P_SIZE)(program, c.byref(size)),
              "nvrtcGetCUBINSize")
        if not size.value:
            raise RuntimeError("NVRTC returned an empty cubin")
        cubin = c.create_string_buffer(size.value)
        check(bind(lib, "nvrtcGetCUBIN", c.c_void_p, BUFFER)(program, cubin), "nvrtcGetCUBIN")
        print(f"Standalone cubin for {arch}: {size.value} bytes")
        if cubin_out is not None:
            with cubin_out.open("xb") as output:
                output.write(cubin.raw)
            print(f"Cubin saved for disassembly: {cubin_out}")
    finally:
        check(destroy(c.byref(program)), "nvrtcDestroyProgram")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("sm_61", "sm_60"), default="sm_61")
    parser.add_argument("--device", type=int, default=0, help="CUDA ordinal after CUDA_VISIBLE_DEVICES filtering")
    parser.add_argument("--nvrtc", default=os.environ.get("STRATA_NVRTC"), help="absolute path to libnvrtc.so.12")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile-only", action="store_true", help="skip Rust and device checks")
    mode.add_argument("--tools-only", action="store_true", help="report tool paths and versions without compiling")
    parser.add_argument("--cubin-out", type=Path, help="save the minimal cubin to a new file")
    args = parser.parse_args()
    if args.tools_only and args.cubin_out is not None:
        parser.error("--cubin-out requires a compilation run")

    print(f"RS01 {datetime.now(timezone.utc).isoformat()} {args.arch}")
    print(f"Host: {platform.platform()}; Python {platform.python_version()}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    probe("checkout SHA", lambda: command("git", "rev-parse", "HEAD"), required=False)
    if args.tools_only:
        inspect_tools(args.nvrtc)
        print("SKIP compilation, CUDA device checks and GPU tests (--tools-only)")
        return 0
    results = []
    if args.compile_only:
        print("SKIP Rust, Cargo, NVIDIA driver and hardware checks (--compile-only)")
    else:
        results.append(probe("Rust", lambda: rust_version("rustc")))
        results.append(probe("Cargo", lambda: rust_version("cargo")))
        probe("nvcc on PATH", lambda: command("nvcc", "--version"), required=False)
        results.append(probe("NVIDIA driver and VRAM via nvidia-smi", lambda: command(
            "nvidia-smi", "--query-gpu=index,pci.bus_id,name,driver_version,memory.total,memory.free", "--format=csv")))
        results.append(probe("CUDA device attributes", lambda: inspect_driver(args.device, args.arch)))
    results.append(probe(f"NVRTC minimal cubin for {args.arch}",
                         lambda: compile_cubin(args.nvrtc, args.arch, args.cubin_out)))
    print("SKIP CUDA module load, kernel execution and engine tests (outside probe scope)")
    failed = results.count(False)
    print(f"RS01 summary: {failed} failed required checks")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
