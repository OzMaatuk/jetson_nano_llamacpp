#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TQ_COMMIT="d3bd7193ba66c15963fd1c59448f22019a8caf6e"
TQ_REPO="https://github.com/TheTom/llama-cpp-turboquant.git"
SRC_DIR="${HOME}/llama-cpp-turboquant"
PREFIX="${1:-${HOME}/llama-jetson-build}"
STUB_INC="${SRC_DIR}/.cuda10-stub-include"

# Parse --clear flag (deletes build/ before building)
CLEAR_BUILD=false
for arg in "$@"; do
    case "$arg" in
        --clear) CLEAR_BUILD=true ;;
    esac
done

echo "== 1/8: sanity checks =="
export PATH="/usr/local/cuda-10.2/bin:/usr/local/cuda-10.2/nvvm/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}"
export CC=/usr/bin/gcc-8
export CXX=/usr/bin/g++-8
command -v nvcc >/dev/null || { echo "nvcc not found"; exit 1; }
nvcc --version | grep -oP 'release \K[0-9.]+'
gcc -dumpversion

echo "== 2/8: clean and revert =="
cd "${SRC_DIR}" 2>/dev/null || true
rm -rf build
git checkout -- . 2>/dev/null || true

echo "== 3/8: clone/checkout =="
if [ ! -d "${SRC_DIR}/.git" ]; then git clone "${TQ_REPO}" "${SRC_DIR}"; fi
cd "${SRC_DIR}"
git fetch --tags origin
git checkout -f "${TQ_COMMIT}"

echo "== 4/8: base patches =="
python3 - "$SRC_DIR" <<'PYEOF'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
def patch(path, old, new, label):
    p = root / path
    if not p.exists(): return
    s = p.read_text()
    if new in s or old not in s: return
    p.write_text(s.replace(old, new, 1))
    print(" patch:", label)

patch("CMakeLists.txt", 'project("llama.cpp" C CXX)\n', 'project("llama.cpp" C CXX)\n\nif (NOT CMAKE_CUDA_ARCHITECTURES)\n    set(CMAKE_CUDA_ARCHITECTURES "53")\nendif()\n\n', "sm_53")
patch("ggml/CMakeLists.txt", 'project("ggml" C CXX)\n', 'project("ggml" C CXX)\n\nlink_libraries(stdc++fs)\nadd_link_options(-Wl,--copy-dt-needed-entries)\n\n', "gcc8 fs")
patch("ggml/src/ggml-cuda/allreduce.cu", "            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);", "            const ggml_cuda_ar_slot_info slot_info = ggml_cuda_ar_acquire_slot(p);\n            const int slot = slot_info.slot;\n            const int token = slot_info.token;", "struct bind")

# CPU backend on aarch64: add NEON compat stubs to include path
cpu_cmake = root / "ggml/src/ggml-cpu/CMakeLists.txt"
if cpu_cmake.exists():
    s = cpu_cmake.read_text()
    if "${STUB_INC}" not in s:
        # Add STUB_INC to ggml-cpu target's include path
        s = s.replace(
            'target_include_directories(${GGML_CPU_NAME} PRIVATE . ggml-cpu)',
            'target_include_directories(${GGML_CPU_NAME} PRIVATE . ggml-cpu ${STUB_INC})'
        )
        # Force-include arm_neon_compat.h so all ggml-cpu files get the NEON shims
        s = s.replace(
            'target_compile_options(${GGML_CPU_NAME} PRIVATE ${ARCH_FLAGS})',
            'target_compile_options(${GGML_CPU_NAME} PRIVATE ${ARCH_FLAGS} -include arm_neon_compat.h)'
        )
        cpu_cmake.write_text(s)
        print(" patch: arm_neon_compat include for ggml-cpu")
    if "GGML_CPU_ALL_VARIANTS" not in s or "aarch64" not in s:
        # Ensure CPU backend is enabled on aarch64
        s = s.replace('#ggml_add_backend(CPU) # skipped on aarch64', 'ggml_add_backend(CPU)')
        s = s.replace('#ggml_add_cpu_backend_variant_impl("") # skipped on aarch64', 'ggml_add_cpu_backend_variant_impl("")')
        cpu_cmake.write_text(s)
        print(" patch: enable CPU backend on aarch64")
PYEOF

# CUDA 10.2 lacks CUDA_R_16BF (added in CUDA 11)
vendors_cuda="${SRC_DIR}/ggml/src/ggml-cuda/vendors/cuda.h"
if [ -f "${vendors_cuda}" ]; then
    if ! grep -q "CUDA_R_16BF" "${vendors_cuda}"; then
        echo '' >> "${vendors_cuda}"
        echo '/* CUDA 10.2 lacks CUDA_R_16BF (added in CUDA 11) */' >> "${vendors_cuda}"
        echo '#if CUDART_VERSION < 11020' >> "${vendors_cuda}"
        echo '#define CUDA_R_16BF 18' >> "${vendors_cuda}"
        echo '#endif' >> "${vendors_cuda}"
        echo " patch: CUDA_R_16BF stub"
    fi
fi

# Gate BF16 cublasGemmEx for CUDA < 11
ggml_cuda_cu="${SRC_DIR}/ggml/src/ggml-cuda/ggml-cuda.cu"
if [ -f "${ggml_cuda_cu}" ]; then
    cat > /tmp/fix_bf16.py << 'PYEOF'
import sys
f = sys.argv[1]
s = open(f).read()
# CUDA 10.2 lacks cublasGemmEx with CUDA_R_16BF (BF16 tensor op).
# Remove the entire BF16 branch; FP16 path follows directly.
s = s.replace(
    '    if (src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0) && row_diff == src0->ne[1]) {\n'
    '        ggml_cuda_pool_alloc<nv_bfloat16> src1_as_bf16(ctx.pool(id));\n'
    '        if (src1->type != GGML_TYPE_BF16) {\n'
    '            const to_bf16_cuda_t to_bf16_cuda = ggml_get_to_bf16_cuda(src1->type);\n'
    '            GGML_ASSERT(to_bf16_cuda != nullptr);\n'
    '            size_t ne = src1_ncols*ne10;\n'
    '            src1_as_bf16.alloc(ne);\n'
    '            to_bf16_cuda(src1_ddf_i, src1_as_bf16.get(), ne, stream);\n'
    '        }\n'
    '        const nv_bfloat16 * src1_ptr = src1->type == GGML_TYPE_BF16 ? (const nv_bfloat16 *) src1_ddf_i : src1_as_bf16.get();\n'
    '        const nv_bfloat16 * src0_ptr = (const nv_bfloat16 *)src0_dd_i;\n'
    '        ggml_cuda_pool_alloc<nv_bfloat16> dst_bf16(ctx.pool(id), row_diff*src1_ncols);\n'
    '\n'
    '        const float alpha_f32 = 1.0f;\n'
    '        const float beta_f32  = 0.0f;\n'
    '\n'
    '        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));\n'
    '        CUBLAS_CHECK(\n'
    '            cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,\n'
    '                    row_diff, src1_ncols, ne10,\n'
    '                    &alpha_f32,  src0_ptr,       CUDA_R_16BF, ne00,\n'
    '                                 src1_ptr,       CUDA_R_16BF, ne10,\n'
    '                    &beta_f32,   dst_bf16.get(), CUDA_R_16BF, ldc,\n'
    '                    CUBLAS_COMPUTE_32F,\n'
    '                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));\n'
    '\n'
    '        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);\n'
    '        to_fp32_cuda(dst_bf16.get(), dst_dd_i, row_diff*src1_ncols, stream);\n'
    '    } else if (((GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA)',
    '    // BF16 not supported on CUDA 10.2 (cublasGemmEx CUDA_R_16BF)\n'
    '    if (((GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA)'
)
open(f, 'w').write(s)
print(' patch: BF16 CUDA < 11 guard')
PYEOF
    python3 /tmp/fix_bf16.py "${ggml_cuda_cu}"
fi

echo "== 5/8: syntax engine =="
"${SCRIPT_DIR}/fix_cuda_syntax.sh" "${SRC_DIR}"

# Also fix CPU backend files for __builtin_unreachable etc.
python3 - "$SRC_DIR" <<'PYEOF'
import pathlib, sys, re
cpu_dir = pathlib.Path(sys.argv[1]) / "ggml" / "src" / "ggml-cpu"
for fp in cpu_dir.rglob("*"):
    if fp.suffix in [".c", ".cpp", ".h"]:
        s = fp.read_text()
        orig = s
        s = re.sub(r'\b__builtin_unreachable\s*\(\s*\)\s*;', ';', s)
        s = re.sub(r'\b__builtin_assume\s*\([^)]*\)\s*;', ';', s)
        if s != orig:
            fp.write_text(s)
            print(f"  ✓ fixed: {fp.relative_to(cpu_dir)}")
PYEOF

echo "== 6/8: bf16 stubs =="
mkdir -p "${STUB_INC}"
cat > "${STUB_INC}/cuda_bf16.h" <<'EOF'
#pragma once
#include <cuda_fp16.h>
typedef __half  nv_bfloat16; typedef __half  __nv_bfloat16;
typedef __half2 nv_bfloat162; typedef __half2 __nv_bfloat162;
__host__ __device__ __forceinline__ __half __float2bfloat16(float x) { return __float2half(x); }
__host__ __device__ __forceinline__ float __bfloat162float(__half x) { return __half2float(x); }
__host__ __device__ __forceinline__ __half2 __float22bfloat162_rn(float2 x) { return __float22half2_rn(x); }
__host__ __device__ __forceinline__ float2 __bfloat1622float2(__half2 x) { return __half22float2(x); }
EOF
cat > "${STUB_INC}/cuda_bf16_math.h" <<'EOF'
#pragma once
#include "cuda_bf16.h"
EOF
cat > "${STUB_INC}/arm_neon_compat.h" <<'EOF'
#pragma once
#include <arm_neon.h>
/* GCC 8.5 on Jetson Nano lacks vld1q_s8_x4 and vld1q_u8_x4 (added in GCC 9) */
static __inline__ __attribute__((__always_inline__)) int8x16x4_t  vld1q_s8_x4(const int8_t *p)  { int8x16x4_t r; r.val[0]=vld1q_s8(p); r.val[1]=vld1q_s8(p+16); r.val[2]=vld1q_s8(p+32); r.val[3]=vld1q_s8(p+48); return r; }
static __inline__ __attribute__((__always_inline__)) uint8x16x4_t vld1q_u8_x4(const uint8_t *p) { uint8x16x4_t r; r.val[0]=vld1q_u8(p); r.val[1]=vld1q_u8(p+16); r.val[2]=vld1q_u8(p+32); r.val[3]=vld1q_u8(p+48); return r; }
EOF

# Patch CMakeLists to use the compat header for CPU backend
python3 - "$SRC_DIR" <<'PYEOF'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
cpu_cmake = root / "ggml/src/CMakeLists.txt"
if cpu_cmake.exists():
    s = cpu_cmake.read_text()
    if "arm_neon_compat" not in s:
        # Add include path for CPU backend
        s = s.replace('target_include_directories(${target} PUBLIC', 'target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/.. ${STUB_INC})\n    target_include_directories(${target} PUBLIC')
        cpu_cmake.write_text(s)
        print(" patch: arm_neon_compat")
PYEOF

echo "== 7/8: configure =="
cmake -B build -S . \
    -DSTUB_INC="${STUB_INC}" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
    -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8-a \
    -DCMAKE_CUDA_ARCHITECTURES=53 -DCMAKE_CUDA_STANDARD=14 -DCMAKE_CUDA_STANDARD_REQUIRED=ON \
    -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON \
    -DBUILD_TESTS=OFF \
    -DGGML_BACKEND_DL=ON \
    -DCMAKE_CUDA_FLAGS="-I${STUB_INC}" \
    -DCMAKE_C_FLAGS="-I${STUB_INC}" -DCMAKE_CXX_FLAGS="-I${STUB_INC}"

echo "== 8/8: build =="
if $CLEAR_BUILD; then
    rm -rf build
    echo "  cleared build/ directory"
    echo "  re-running configure..."
    cmake -B build -S . \
        -DSTUB_INC="${STUB_INC}" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
        -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8-a \
        -DCMAKE_CUDA_ARCHITECTURES=53 -DCMAKE_CUDA_STANDARD=14 -DCMAKE_CUDA_STANDARD_REQUIRED=ON \
        -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON \
        -DBUILD_TESTS=OFF \
        -DGGML_BACKEND_DL=ON \
        -DCMAKE_CUDA_FLAGS="-I${STUB_INC}" \
        -DCMAKE_C_FLAGS="-I${STUB_INC}" -DCMAKE_CXX_FLAGS="-I${STUB_INC}"
fi
cmake --build build -j4
echo "Done. Binaries: ${SRC_DIR}/build/bin/"
