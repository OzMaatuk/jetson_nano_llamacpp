# llama-cpp-turboquant — CUDA 10.2 Build on Jetson Nano

## Overview

Builds TheTom/llama-cpp-turboquant on a Jetson Nano running CUDA 10.2 / JetPack 4.x / SM 53 / GCC 8.5 / C++14. and Qwen3 support.

## Prerequisites

- Jetson Nano with CUDA 10.2 and GCC 8.5
- SSH access from host to Jetson (`jetsonbox` alias)
- Repository cloned at `~/llama-cpp-turboquant` on the Jetson

## Build Scripts

- **`fix_cuda10.sh`** — Main build pipeline:
  1. Sanity checks (CUDA, GCC versions)
  2. Clean checkout
  3. Clone/checkout target commit
  4. Base patches (SM 53, GCC 8 fs, CPU backend with NEON stubs, BF16 stubs)
  5. Syntax engine (`fix_cuda_syntax.sh`)
  6. BF16 stub headers
  7. CMake configure
  8. Build

- **`fix_cuda_syntax.sh`** — Syntax fixes for CUDA 10.2 / C++14:
  1. Type trait conversions (`is_same_v` → `is_same<...>::value`)
  2. `if constexpr` → `if`
  3. `[[maybe_unused]]` removal
  4. `__builtin_assume` / `__builtin_unreachable` / `__nv_bool` removal
  5. `__device__ constexpr` variable → `const`
  6. `constexpr` function return type → `const`
  7. `static constexpr` primitive → `static const`
  8. **Static assert fallbacks** → `NO_DEVICE_CODE;`
  9. **Compile-time asserts in if blocks** → removed

## Running the Build

```bash
ssh jetsonbox 'bash ~/llama_build_scripts/fix_cuda10.sh'
```

Add `--clear` for a clean build (deletes `build/` and re-runs configure):

```bash
ssh jetsonbox 'bash ~/llama_build_scripts/fix_cuda10.sh --clear'
```

## Output

On success, binaries are at:
- `build/bin/llama-cli`
- `build/bin/llama-server`

## Known Fixes

| Issue | Fix |
|-------|-----|
| GCC 8 `<filesystem>` | Patch CMakeLists.txt to link `stdc++fs` |
| BF16 tensor ops (CUDA 10.2) | Stub headers + remove BF16 branch |
| `if constexpr` → `if` | Breaks static_assert fallbacks |
| NEON intrinsics in CPU backend | Stub `vld1q_s8_x4` and `vld1q_u8_x4` via `-include arm_neon_compat.h` |
| C++14 type traits | Convert `_v` to `::value` |
| `#endif` before `} else if` | BF16 guard placement fixed |
| Compile-time asserts in if blocks | Removed by post-constexpr pass |
| CPU-dependent tests | Skipped via `-DGGML_BACKEND_DL=ON` |
| `__builtin_unreachable` | Replaced with `;` |
| `__nv_bool` | Replaced with `bool` |
| `__builtin_assume` | Replaced with `;` |
| `[[maybe_unused]]` | Removed |
| `__device__ constexpr` variables | Converted to `const` |
| `constexpr` function return types | Converted to `const` |
| `static constexpr` primitives | Converted to `static const` |
| `vld1q_u8_x2` redefinition | Removed from stub — exists in GCC 8.5 |
| `vld1q_s16_x2` redefinition | Removed from stub — exists in GCC 8.5 |

## Scripts & Files

- `fix_cuda10.sh` — Main pipeline
- `fix_cuda_syntax.sh` — Syntax fixes
- `WORKLOG.md` — Build iteration log
- `SETUP.md` — Setup instructions
