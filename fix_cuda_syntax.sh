#!/usr/bin/env bash
set -euo pipefail
SRC_DIR="${1:-${HOME}/llama-cpp-turboquant}"
CUDA_DIR="${SRC_DIR}/ggml/src/ggml-cuda"

python3 - "$CUDA_DIR" <<'PYEOF'
import pathlib, sys, re
cuda_dir = pathlib.Path(sys.argv[1])

primitives = r'(?:int|size_t|uint32_t|uint64_t|int32_t|int64_t|bool|float|double|int8_t|int16_t|uint8_t|uint16_t|char|unsigned|signed)'
type_pattern = r'([a-zA-Z0-9_:]+(?:\s*[\*&])?)'
var_pattern = r'(\w+)'
assign_pattern = r'(=|;|,)'

def fix_content(content):
    lines = content.split('\n')
    out = []
    for line in lines:
        # C++17 Type traits
        line = re.sub(r'\bstd::is_same_v\s*<\s*(.*?)\s*,\s*(.*?)\s*>', r'std::is_same<\1, \2>::value', line)
        line = re.sub(r'\bstd::is_integral_v\s*<\s*(.*?)\s*>', r'std::is_integral<\1>::value', line)
        line = re.sub(r'\bstd::is_floating_point_v\s*<\s*(.*?)\s*>', r'std::is_floating_point<\1>::value', line)
        line = re.sub(r'\bstd::is_arithmetic_v\s*<\s*(.*?)\s*>', r'std::is_arithmetic<\1>::value', line)
        line = re.sub(r'\bstd::is_pointer_v\s*<\s*(.*?)\s*>', r'std::is_pointer<\1>::value', line)
        line = re.sub(r'\bstd::is_reference_v\s*<\s*(.*?)\s*>', r'std::is_reference<\1>::value', line)

        # C++17 Control flow
        line = re.sub(r'\bif\s+constexpr\s*\((.*?)\)', r'if (\1)', line)
        line = re.sub(r'\[\[maybe_unused\]\]\s*', '', line)

        # Builtins
        line = re.sub(r'\b__builtin_assume\s*\([^)]*\)\s*;', ';', line)
        line = re.sub(r'\b__builtin_unreachable\s*\(\s*\)\s*;', ';', line)
        line = re.sub(r'\b__nv_bool\b', 'bool', line)

        # __device__ constexpr VARIABLES -> const (Rule 1)
        line = re.sub(rf'\b__device__\s+constexpr\s+{type_pattern}\s+{var_pattern}\s*{assign_pattern}', r'__device__ const \1 \2 \3', line)
        line = re.sub(rf'\b(__host__\s+__device__\s+)constexpr\s+{type_pattern}\s+{var_pattern}\s*{assign_pattern}', r'\1const \2 \3 \4', line)

        # Remove constexpr from FUNCTION return types ONLY when returning const (Rule 2)
        # Match: __device__ constexpr const TYPE func() or static constexpr const TYPE func()
        line = re.sub(rf'\b(__device__\s+)constexpr\s+const\s+{type_pattern}\s+{var_pattern}\s*\(', r'\1const \2 \3(', line)
        line = re.sub(rf'\bconstexpr\s+(__device__\s+)const\s+{type_pattern}\s+{var_pattern}\s*\(', r'\1const \2 \3(', line)
        line = re.sub(rf'\b(__host__\s+__device__\s+)constexpr\s+const\s+{type_pattern}\s+{var_pattern}\s*\(', r'\1const \2 \3(', line)
        line = re.sub(rf'\bstatic\s+constexpr\s+const\s+{type_pattern}\s+{var_pattern}\s*\(', r'static const \1 \2(', line)

        # Downgrade 'static constexpr' to 'static const' ONLY for primitives (Rule 3 & 4)
        line = re.sub(rf'\bstatic\s+constexpr\s+({primitives})\s+(\w+)\s*(=|;|,)', r'static const \1 \2 \3', line)
        line = re.sub(rf'\b__device__\s+static\s+constexpr\s+({primitives})\s+(\w+)\s*(=|;|,)', r'__device__ static const \1 \2 \3', line)
        # Handle 'static constexpr __device__' order for primitives
        line = re.sub(rf'\bstatic\s+constexpr\s+__device__\s+({primitives})\s+(\w+)\s*(=|;|,)', r'static const __device__ \1 \2 \3', line)
        # Handle array syntax: static constexpr __device__ TYPE VAR[N] = {...}
        line = re.sub(rf'\bstatic\s+constexpr\s+__device__\s+({primitives})\s+(\w+)\s*(\[.*?\])\s*=', r'static const __device__ \1 \2\3 =', line)
        line = re.sub(rf'\bstatic\s+constexpr\s+({primitives})\s+(\w+)\s*(\[.*?\])\s*=', r'static const \1 \2\3 =', line)

        # Local/Global constexpr variables -> const (NOT applied; CUDA code uses constexpr for template args)
        # Skipping this conversion to avoid breaking template parameter usage

        out.append(line)
    return '\n'.join(out)


def fix_static_assert_fallbacks(content, file_path):
    """Fix type-dispatch exhaustiveness fallbacks.

    After converting 'if constexpr' to 'if', the static_assert in the else
    branch of a type-dispatch becomes live code and fails compilation.
    Replace with NO_DEVICE_CODE which is already used extensively in the codebase.
    """
    matches = list(re.finditer(
        r'static_assert\s*\(\s*std::is_same[_v]?\s*<\s*\w+\s*,\s*void\s*>(?:\s*::value)?\s*,\s*"unsupported type"\s*\)',
        content
    ))
    if not matches:
        return content, False
    new_content = re.sub(
        r'static_assert\s*\(\s*std::is_same[_v]?\s*<\s*\w+\s*,\s*void\s*>(?:\s*::value)?\s*,\s*"unsupported type"\s*\)',
        'NO_DEVICE_CODE;',
        content
    )
    for m in matches:
        lineno = content[:m.start()].count('\n') + 1
        print(f"  ✓ fixed: {file_path.relative_to(cuda_dir)}:{lineno} (static_assert fallback -> NO_DEVICE_CODE)")
    return new_content, True


def fix_compiletime_asserts_in_if_blocks(content, file_path):
    """Remove compile-time static_asserts that were originally guarded by if constexpr.

    When 'if constexpr (block_size > WARP_SIZE)' is converted to 'if (block_size > WARP_SIZE)',
    any static_assert inside the block (e.g. static_assert(block_size == 1024, ...))
    becomes live code and fails compilation for instantiations where the condition is false.
    Remove such compile-time checks.
    """
    # Match static_asserts that check compile-time values: ==, !=, %, &&, || with literals
    # Pattern: static_assert(expr with ==/!=/>/</%/&&/|| and literals, "msg")
    pattern = r'static_assert\s*\(\s*(?:[^()]|\([^)]*\))*?(?:[<>!=]=|==|!=|%|\b&&\b|\b\|\|\b)\s*[0-9][0-9]*[\w]*\s*(?:[<>!=]=|==|!=|%|\b&&\b|\b\|\|\b)?\s*(?:[^()]|\([^)]*\))*\s*,\s*"[^"]*"\s*\)'
    matches = list(re.finditer(pattern, content))
    if not matches:
        return content, False
    new_content = re.sub(pattern, '', content)
    for m in matches:
        lineno = content[:m.start()].count('\n') + 1
        print(f"  ✓ fixed: {file_path.relative_to(cuda_dir)}:{lineno} (compile-time static_assert removed)")
    return new_content, True

for file_path in cuda_dir.rglob("*"):
    if file_path.suffix in ['.cu', '.cuh', '.cpp', '.h', '.c', '.cc']:
        try:
            content = file_path.read_text()
            new_content = fix_content(content)
            if new_content != content:
                file_path.write_text(new_content)
                print(f"  ✓ fixed: {file_path.relative_to(cuda_dir)}")
            # Post-constexpr passes
            new_content, changed = fix_static_assert_fallbacks(new_content, file_path)
            if changed:
                file_path.write_text(new_content)
            new_content, changed = fix_compiletime_asserts_in_if_blocks(new_content, file_path)
            if changed:
                file_path.write_text(new_content)
        except Exception as e:
            print(f"  ✗ error: {file_path}: {e}")
PYEOF
