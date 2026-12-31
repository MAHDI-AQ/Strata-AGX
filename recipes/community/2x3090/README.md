# 2x RTX 3090 (sm_86, 48 GiB VRAM)

Generated deterministically from [`configs/agx-profiles.json`](../../../configs/agx-profiles.json) by `python3 tools/agx_wizard.py --render-community-recipes`.

- **Default Split (display):** `--layer-split 14 --split-device 1`
- **Default Capacity:** `4 × 512K` (`--kv q4_0`)
- **Status:** Verified baseline available in [`docs/agx/COMMUNITY-RECIPES.md`](../../../docs/agx/COMMUNITY-RECIPES.md).
- **Power Cap:** Lock each card to **`285 W`** (`sudo nvidia-smi -pl 285`) on consumer `1000 W` PSUs.

## Files in This Folder

| File | Host RAM Tier | PLE Mode | Notes |
| :--- | :--- | :--- | :--- |
| [`config-32g.json`](config-32g.json) | `32 GiB` | `Q8_0` (`direct` NVMe) | Runs with 0 swap on 32 GiB PCs and WSL2 via NVMe O_DIRECT PLE reads; requires a fast NVMe SSD. |
| [`config-64g.json`](config-64g.json) | `64 GiB` | `Q8_0` (`ram` + THP) | Workstation sweet spot: Q8_0 PLE (~21 GiB) stays in RAM with 2 MiB THP and zero NVMe PLE I/O stall. |
| [`config-96g.json`](config-96g.json) | `96 GiB+` | `BF16` (`ram` + THP) | Maximum quality and decode speed: full BF16 PLE (~40 GiB) in RAM with zero n-gram quantization loss. |
| [`docker-compose.yml`](docker-compose.yml) | All | Via `MODEL_PATH` / `STRATA_SET` | Binds `127.0.0.1:8080`, `memlock=-1`, `shm_size=2g`. |

> **BF16 PLE caveat:** `config-32g.json` and `config-64g.json` select `Q8_0` PLE so `Qwen4-35B-A3B` fits `32–64 GiB` hosts. Use `config-96g.json` (`BF16` PLE, `~39–40 GiB` RAM-locked via `2 MiB` THP) on `>= 96 GiB` hosts to match the full-precision quality/parity baseline.

## Build & Launch

```sh
# 1. Build for sm_86
cmake -S engine -B build-q4lite-sm86 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86" -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32 && cmake --build build-q4lite-sm86 -j

# 2. Launch locally (swap config-64g.json for 32g or 96g)
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py --engine strata --port 8080 --config recipes/community/2x3090/config-64g.json

# 3. Or build & launch via Docker Compose (uses tools/docker/Dockerfile.src + /data volume)
STRATA_COMMIT=$(git rev-parse HEAD) docker compose -f recipes/community/2x3090/docker-compose.yml up -d --build

# 4. Verify health + tool calling
python3 tools/agx_wizard.py --verify-server http://127.0.0.1:8080
```
