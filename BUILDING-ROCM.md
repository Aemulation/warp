# Building the ROCm wheel

How the `warp-lang 1.15.0+rocm10.0.0` wheel on this fork's
[releases](https://github.com/Aemulation/warp/releases) is built. It is used by
booster-lab's `rocm` extra.

This branch (`rocm-1.15-gfx1030`) is AMD's `release/1.15.0.amd0`
([AMD-Ecosystem/warp](https://github.com/AMD-Ecosystem/warp)) plus:

- compat shims that MJX 3.13's vendored Warp FFI (written against Warp 1.17) needs;
- the version labelled `1.15.0+rocm10.0.0` (`VERSION.md`, `warp/config.py`,
  `warp/native/version.h`, `docs/user_guide/installation.rst`).

## Why the pip ROCm SDK

The wheel is built against AMD's pip ROCm SDK (`rocm` / `rocm-sdk-*` packages on
PyTorch's ROCm index), the same runtime PyTorch's `rocm10.0` wheels install, not
against a system ROCm in `/opt/rocm`:

- At runtime Warp preloads the HIP runtime from the pip `rocm_sdk` package, so Warp
  and PyTorch share one HIP runtime. Two different HIP runtimes in one process crash.
- No system ROCm install is needed on the machines that use the wheel.
- `setup.py` turns the `+rocmX.Y` version label into the dependency
  `rocm>=X.Y,<X.(Y+1)`, and refuses to build if the label does not match the ROCm
  version the library was built against (`warp/bin/warp.so.rocm`).

Import torch before warp, so the HIP runtime torch loads is the one Warp reuses.

## Steps

### 1. Source

```bash
git clone https://github.com/Aemulation/warp.git
cd warp
git checkout rocm-1.15-gfx1030
```

### 2. ROCm dev SDK (about 4.2 GB)

```bash
uv venv -p 3.13 .venv-rocmsdk
VIRTUAL_ENV=.venv-rocmsdk uv pip install \
    --index https://download.pytorch.org/whl/rocm10.0 "rocm[devel]==10.0.0" numpy
```

Use `--index`, not `--index-url`: it gives PyTorch's index priority over PyPI, which
only has a placeholder `rocm` 0.1.0.

### 3. Native libraries (about a minute per GPU architecture)

```bash
.venv-rocmsdk/bin/python build_lib.py \
    --rocm-path "$(.venv-rocmsdk/bin/rocm-sdk path --root)" \
    --hip-arch gfx1030 \
    --no-rocm-rpath -j 12
```

- `--hip-arch` takes a comma-separated list, e.g. `gfx1030,gfx1100,gfx1201`. The
  published wheel is gfx1030 only (RX 6000 series), the only GPU it was tested on.
- `--no-rocm-rpath` keeps the build machine's paths out of the library; the HIP
  runtime comes from the pip `rocm_sdk` package instead.

Output: `warp/bin/warp.so`, `warp/bin/warp-clang.so` and `warp/bin/warp.so.rocm`
(the ROCm version the library was built against).

### 4. Wheel

```bash
uv build --wheel -o dist
# dist/warp_lang-1.15.0+rocm10.0.0-py3-none-manylinux_2_28_x86_64.whl
```

### 5. Test in a clean venv

```bash
uv venv -p 3.13 /tmp/wheeltest
VIRTUAL_ENV=/tmp/wheeltest uv pip install \
    --index https://download.pytorch.org/whl/rocm10.0 dist/warp_lang-*.whl
cd /tmp && /tmp/wheeltest/bin/python -I - <<'EOF'
import warp as wp

@wp.kernel
def k(a: wp.array(dtype=float)):
    i = wp.tid()
    a[i] = float(i) * 2.0

a = wp.zeros(1024, dtype=float, device="cuda:0")
wp.launch(k, dim=1024, inputs=[a], device="cuda:0")
assert a.numpy().sum() == 1047552
# The HIP libraries must come from the venv's _rocm_sdk_core, not /opt/rocm:
print({l.split()[-1] for l in open("/proc/self/maps") if "amdhip64" in l or "hiprtc.so" in l})
EOF
```

### 6. Publish

```bash
git push <fork remote> HEAD:rocm-1.15-gfx1030
gh release create v1.15.0-rocm10.0.0-gfx1030 -R Aemulation/warp \
    --target "$(git rev-parse HEAD)" \
    --title "warp-lang 1.15.0+rocm10.0.0 (gfx1030)" \
    --notes-file release_notes.md \
    dist/warp_lang-1.15.0+rocm10.0.0-py3-none-manylinux_2_28_x86_64.whl
```

The tag uses `-rocm` instead of `+rocm` to keep `+` out of the tag name. In the asset
URL the `+` of the wheel's filename is encoded as `%2B`; that URL is what booster-lab's
`pyproject.toml` points to.

## New versions

For another Warp release, ROCm version or more GPU architectures:

1. Rebase this branch on the new AMD release branch.
2. Set the version label to the new ROCm version (the four files listed above).
3. Repeat steps 2–6, with the matching PyTorch ROCm index and a new release tag.
4. In booster-lab's `pyproject.toml`, update the wheel URL and the `torch` / `rocm` pins
   and the PyTorch index URL, then run `uv lock`.
