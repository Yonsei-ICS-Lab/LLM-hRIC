#!/usr/bin/env python3
"""Container-only source adjustments, applied to the copy inside the image at build time.

1. OAI CMake: the host build uses -march=native and auto-detects GFNI/VPCLMULQDQ, which would make
   the image crash on CPUs other than the build host's. The image targets a fixed ISA level instead
   (default haswell = AVX2/FMA/BMI2: Intel Haswell / AMD Zen 1 and newer; GCC 10 has no x86-64-v3).
2. run_e2e_rfsim.sh:
   * the Python interpreter (host: Anaconda base) becomes overridable -> /opt/venv in the image;
   * CORE_MODE=external: the OAI 5GC runs as sibling containers started by docker-compose.yml, so the
     launcher restarts/inspects them by name through the Docker socket instead of running
     `docker compose` on a host-side compose file.
Every replacement must match exactly once; otherwise the build fails instead of silently diverging.
"""
import argparse
from pathlib import Path

LLM = "openair2/E2AP/flexric/examples/xApp/python3/llm_hric"


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{path}: expected exactly one match, found {count}:\n{old}")
    path.write_text(text.replace(old, new))


def patch_cmake(oai: Path, march: str) -> None:
    cml = oai / "CMakeLists.txt"
    replace_once(cml, '"${C_FLAGS_PROCESSOR} -mno-avx512f -march=native"',
                 f'"${{C_FLAGS_PROCESSOR}} -mno-avx512f -march={march}"')
    replace_once(cml, '-DSIMDE_X86_AVX2_NATIVE -DSIMDE_X86_VPCLMULQDQ_NATIVE"', '-DSIMDE_X86_AVX2_NATIVE"')


EXTERNAL_CORE = r'''CORE_MODE="${CORE_MODE:-compose}"   # compose | external (5GC containers managed outside this script)
CORE_CONTAINERS="${CORE_CONTAINERS:-rfsim5g-mysql rfsim5g-oai-amf rfsim5g-oai-smf rfsim5g-oai-upf rfsim5g-oai-ext-dn}"
CORE_RESTART_CONTAINERS="${CORE_RESTART_CONTAINERS:-rfsim5g-oai-amf rfsim5g-oai-smf rfsim5g-oai-upf rfsim5g-oai-ext-dn}"

start_core_external() {
  # Same effect as `compose down && up` on the host: every stack start gets fresh AMF/SMF/UPF state.
  local c
  for c in $CORE_CONTAINERS; do
    docker inspect "$c" >/dev/null 2>&1 || { echo "5GC container $c not found; start it with 'docker compose up -d'" >&2; exit 1; }
  done
  docker start rfsim5g-mysql >/dev/null
  for c in $CORE_RESTART_CONTAINERS; do
    echo "restarting $c"
    docker restart "$c" >/dev/null
    sleep 2
  done
}

'''


def patch_launcher(oai: Path) -> None:
    sh = oai / LLM / "run_e2e_rfsim.sh"
    replace_once(sh, 'CONDA_BASE="/home/ics1/anaconda3"\nLLM_HRIC_PYTHON="$CONDA_BASE/bin/python"\n',
                 'CONDA_BASE="${CONDA_BASE:-/home/ics1/anaconda3}"\n'
                 'LLM_HRIC_PYTHON="${LLM_HRIC_PYTHON:-$CONDA_BASE/bin/python}"\n')
    replace_once(sh, "start_core() {\n",
                 EXTERNAL_CORE + 'start_core() {\n  if [[ "$CORE_MODE" == "external" ]]; then\n'
                 '    start_core_external\n  else\n')
    # close the if/else opened above: the original body ends with the ext-dn route block + "}"
    replace_once(sh, '  echo "starting OAI 5GC docker services: $CORE_SERVICES"\n'
                     '  docker compose -f "$CORE_DIR/docker-compose.yaml" up -d $CORE_SERVICES\n'
                     '  wait_core\n',
                 '  echo "starting OAI 5GC docker services: $CORE_SERVICES"\n'
                 '  docker compose -f "$CORE_DIR/docker-compose.yaml" up -d $CORE_SERVICES\n'
                 '  fi\n'
                 '  wait_core\n')
    replace_once(sh, '  require_file "$CORE_DIR/docker-compose.yaml"\n',
                 '  [[ "$CORE_MODE" == "external" ]] || require_file "$CORE_DIR/docker-compose.yaml"\n')
    replace_once(sh, '  docker compose -f "$CORE_DIR/docker-compose.yaml" down || true\n',
                 '  if [[ "$CORE_MODE" != "external" ]]; then\n'
                 '    docker compose -f "$CORE_DIR/docker-compose.yaml" down || true\n'
                 '  fi\n')
    replace_once(sh, '  docker compose -f "$CORE_DIR/docker-compose.yaml" ps $CORE_SERVICES || true\n',
                 '  if [[ "$CORE_MODE" == "external" ]]; then\n'
                 '    docker ps -a --filter name=rfsim5g- --format "table {{.Names}}\\t{{.Status}}" || true\n'
                 '  else\n'
                 '    docker compose -f "$CORE_DIR/docker-compose.yaml" ps $CORE_SERVICES || true\n'
                 '  fi\n')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--oai", type=Path, required=True)
    p.add_argument("--march", default="haswell")
    p.add_argument("--part", choices=("cmake", "launcher"), required=True)
    a = p.parse_args()
    if a.part == "cmake":
        patch_cmake(a.oai, a.march)
    else:
        patch_launcher(a.oai)
    print(f"patched {a.part}")


if __name__ == "__main__":
    main()
