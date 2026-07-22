# Setup — llama-cpp-turboquant on Jetson Nano

## Architecture

- **Build machine (host):** Scripts live in `~/agent_workspace/`
- **Target (Jetson Nano):** `ssh jetsonbox` alias
- **Repository:** `~/llama-cpp-turboquant` on the Jetson
- **Build pipeline:** `fix_cuda10.sh` → `fix_cuda_syntax.sh` → cmake → build

## Jetson Nano Prerequisites

- CUDA 10.2 at `/usr/local/cuda-10.2`
- GCC 8.5 at `/usr/bin/gcc-8`
- CMake installed
- Git installed

## SSH Setup

Configure `~/.ssh/config` on the host:
```
Host jetsonbox
    HostName <jetson-ip>
    User <username>
```

## Workflow

1. **Sync scripts** to the Jetson:
   ```bash
   scp ~/agent_workspace/*.sh jetsonbox:~/llama_build_scripts/
   ```

2. **Clone the repository** (one-time):
   ```bash
   ssh jetsonbox 'git clone https://github.com/TheTom/llama-cpp-turboquant.git ~/llama-cpp-turboquant'
   ```

3. **Run the build:**
   ```bash
   ssh jetsonbox 'bash ~/llama_build_scripts/fix_cuda10.sh'
   ```

   Add `--clear` for a clean build (deletes `build/` and re-runs configure): `fix_cuda10.sh --clear`

4. **Verify binaries:**
   ```bash
   ssh jetsonbox 'ls -la ~/llama-cpp-turboquant/build/bin/llama-cli ~/llama-cpp-turboquant/build/bin/llama-server'
   ```

## Build Pipeline

`fix_cuda10.sh` performs these steps:
1. Sanity checks (CUDA, GCC versions)
2. Clean checkout (`git checkout -- .`)
3. Clone/checkout target commit
4. Base patches (SM 53, GCC 8 fs, CPU backend with NEON stubs, BF16 stubs)
5. Run `fix_cuda_syntax.sh` (C++14 compatibility fixes)
6. Generate BF16 stub headers
7. CMake configure (with `-DGGML_BACKEND_DL=ON` to skip CPU-dependent tests)
8. Build (`-j4`)

## Output

On success:
```
Done. Binaries: /home/pc5/llama-cpp-turboquant/build/bin/
```

## Troubleshooting

- Build takes ~30-60 minutes on Jetson Nano (4-core build)
- Check `~/agent_workspace/build_output_*.txt` for error logs
- Run `fix_cuda10.sh` again after fixing errors — it does `git checkout -- .` first
- See `WORKLOG.md` for iteration history
- CPU backend requires NEON compat stubs (`arm_neon_compat.h`) — only `vld1q_s8_x4` and `vld1q_u8_x4` are stubbed; `vld1q_u8_x2` and `vld1q_s16_x2` exist in GCC 8.5

## Files

| File | Purpose |
|------|---------|
| `fix_cuda10.sh` | Main build pipeline |
| `fix_cuda_syntax.sh` | C++14/CUDA 10.2 syntax fixes |
| `README.md` | Project documentation |
| `SETUP.md` | This file |
| `WORKLOG.md` | Build iteration log |
