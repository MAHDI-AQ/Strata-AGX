#!/usr/bin/env bash
# tools/agx/ampere_host_affinity_tune.sh - Hybrid P-core/E-core CPU affinity & jitter tuner
# for multi-GPU serving hosts on Linux and WSL2.
#
# Avoids logical vCPU 0 (primary IRQ hotspot) for hot inference engine threads
# (strata-host / strata-stage / strata-hand), pins engine threads to dedicated P-core vCPUs,
# and isolates vision / HTTP / sidecar threads onto upper E-core / auxiliary vCPUs.
set -euo pipefail

DRY_RUN=0
JSON_OUT=0
PRINT_WIN_GUIDE=0
VCPUS_OVERRIDE=""
PCORE_OVERRIDE=""
VISION_OVERRIDE=""
PROCESS_PATTERN="strata-host|strata-stage|strata-hand"
PIDS=()

usage() {
    cat <<'EOF'
Usage: ampere_host_affinity_tune.sh [OPTIONS]

Tune hybrid P-core/E-core CPU affinity on Linux/WSL2 multi-GPU serving hosts:
  - Reserves vCPU 0 for interrupts (excluded from hot engine threads when N >= 2).
  - Pins hot engine threads (strata-host / strata-stage / strata-hand) onto P-core vCPUs.
  - Isolates vision, HTTP, and sidecar threads onto upper vCPUs.

Options:
  --pid <PID>                  Target PID (repeatable; positive integer).
  --process-pattern <REGEX>    Process regex when --pid is omitted
                               (default: strata-host|strata-stage|strata-hand).
  --vcpus <N>                  Override detected logical vCPU count (positive integer).
  --pcore-cpus <CPULIST>       Override P-core CPU list (e.g. 0-15 or 1-15).
  --vision-cpus <CPULIST>      Override vision/HTTP/sidecar CPU list (e.g. 16-23).
  --dry-run                    Print computed topology and commands without pinning.
  --json                       Emit machine-readable JSON output.
  --print-windows-power-guide  Print reversible Windows host powercfg latency guide.
  -h, --help                   Show this help message and exit.
EOF
}

die() {
    printf 'ampere_host_affinity_tune: ERROR: %s\n' "$1" >&2
    exit 2
}

json_escape() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    s="${s//$'\n'/\\n}"
    s="${s//$'\r'/}"
    s="${s//$'\t'/\\t}"
    printf '%s' "$s"
}

is_pos_int() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

validate_cpulist() {
    local list="$1"
    local max_vcpus="$2"
    local label="$3"
    [[ -n "$list" ]] || die "${label} must not be empty"
    [[ "$list" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || die "invalid CPU list syntax for ${label}: '${list}'"
    local IFS=','
    local part a b
    for part in $list; do
        if [[ "$part" == *-* ]]; then
            a="${part%-*}"
            b="${part#*-}"
            (( a <= b )) || die "descending CPU range in ${label}: '${part}'"
            (( b < max_vcpus )) || die "CPU ${b} in ${label} exceeds vcpu count ${max_vcpus}"
        else
            a="$part"
            (( a < max_vcpus )) || die "CPU ${a} in ${label} exceeds vcpu count ${max_vcpus}"
        fi
    done
}

expand_cpulist() {
    local list="$1"
    local IFS=','
    local part a b i
    local -a out=()
    for part in $list; do
        if [[ "$part" == *-* ]]; then
            a="${part%-*}"
            b="${part#*-}"
            for (( i = a; i <= b; ++i )); do
                out+=("$i")
            done
        else
            out+=("$part")
        fi
    done
    printf '%s\n' "${out[@]}" | sort -n -u
}

compress_cpus() {
    local -a arr=("$@")
    local n="${#arr[@]}"
    if (( n == 0 )); then
        printf ''
        return 0
    fi
    local res=""
    local start="${arr[0]}"
    local prev="${arr[0]}"
    local i cur
    for (( i = 1; i < n; ++i )); do
        cur="${arr[$i]}"
        if (( cur == prev + 1 )); then
            prev="$cur"
        else
            if (( start == prev )); then
                res+="${res:+,}${start}"
            else
                res+="${res:+,}${start}-${prev}"
            fi
            start="$cur"
            prev="$cur"
        fi
    done
    if (( start == prev )); then
        res+="${res:+,}${start}"
    else
        res+="${res:+,}${start}-${prev}"
    fi
    printf '%s' "$res"
}

strip_cpu0() {
    local list="$1"
    local -a kept=()
    local c
    while IFS= read -r c; do
        [[ -n "$c" ]] || continue
        if (( c != 0 )); then
            kept+=("$c")
        fi
    done < <(expand_cpulist "$list")
    if (( ${#kept[@]} == 0 )); then
        printf ''
        return 0
    fi
    compress_cpus "${kept[@]}"
}

print_windows_power_guide_text() {
    cat <<'EOF'
=== Reversible Windows Host Power & Scheduler Tuning Guide (Multi-GPU WSL2 Hosts) ===
Run from an elevated Windows PowerShell prompt. Save the active scheme GUID first so every
change can be reverted cleanly.

1. Record current active power scheme (for instant rollback):
   $orig = (powercfg /getactivescheme)
   Write-Output $orig

2. Switch to High Performance (or duplicate High Performance for serving):
   powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c

3. Disable PCIe Active State Power Management (ASPM) Link State Power Management (AC = 0 = Off):
   powercfg /setacvalueindex SCHEME_CURRENT SUB_PCIEXPRESS EE12F906-D277-404B-B6DA-E5FA1A576DF5 0

4. Keep hybrid P-cores preferred for foreground/WSL2 compute threads and minimize C-state wake jitter:
   powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR HETEROPOLICY 4
   powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR SCHEDPOLICY 2
   powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR SHORTSCHEDPOLICY 2
   powercfg /setacvalueindex SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 100
   powercfg /setactive SCHEME_CURRENT

5. Verify involuntary context switches inside Linux/WSL2:
   grep -E 'voluntary_ctxt_switches|nonvoluntary_ctxt_switches' /proc/<PID>/status

6. Rollback to Balanced / recorded original scheme:
   powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e
   # Or restore exact captured GUID: powercfg /setactive <ORIGINAL_GUID>
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --pid)
            (( $# >= 2 )) || die "--pid requires a value"
            is_pos_int "$2" || die "--pid must be a positive integer, got '$2'"
            PIDS+=("$2")
            shift 2
            ;;
        --process-pattern)
            (( $# >= 2 )) || die "--process-pattern requires a value"
            [[ -n "$2" ]] || die "--process-pattern must not be empty"
            PROCESS_PATTERN="$2"
            shift 2
            ;;
        --vcpus)
            (( $# >= 2 )) || die "--vcpus requires a value"
            is_pos_int "$2" || die "--vcpus must be a positive integer, got '$2'"
            VCPUS_OVERRIDE="$2"
            shift 2
            ;;
        --pcore-cpus)
            (( $# >= 2 )) || die "--pcore-cpus requires a value"
            PCORE_OVERRIDE="$2"
            shift 2
            ;;
        --vision-cpus)
            (( $# >= 2 )) || die "--vision-cpus requires a value"
            VISION_OVERRIDE="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --json)
            JSON_OUT=1
            shift
            ;;
        --print-windows-power-guide)
            PRINT_WIN_GUIDE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option: '$1'"
            ;;
    esac
done

if (( PRINT_WIN_GUIDE == 1 && JSON_OUT == 0 && DRY_RUN == 0 && ${#PIDS[@]} == 0 )) && [[ -z "$VCPUS_OVERRIDE" && -z "$PCORE_OVERRIDE" && -z "$VISION_OVERRIDE" ]]; then
    print_windows_power_guide_text
    exit 0
fi

# 1. Determine logical vCPU count
TOPOLOGY_SOURCE="heuristic"
if [[ -n "$VCPUS_OVERRIDE" ]]; then
    VCPUS="$VCPUS_OVERRIDE"
    TOPOLOGY_SOURCE="override-vcpus"
elif command -v nproc >/dev/null 2>&1; then
    VCPUS="$(nproc)"
    TOPOLOGY_SOURCE="nproc"
elif [[ -r /proc/cpuinfo ]]; then
    VCPUS="$(grep -c '^processor[[:space:]]*:' /proc/cpuinfo || echo 0)"
    TOPOLOGY_SOURCE="proc-cpuinfo"
else
    die "unable to determine logical vCPU count (pass --vcpus <N>)"
fi
is_pos_int "$VCPUS" || die "detected invalid logical vCPU count: '${VCPUS}'"

# 2. Compute P-core, hot engine (CPU-0 excluded), and vision/sidecar CPU sets
PCORE_POOL=""
ENGINE_CPUS=""
VISION_CPUS=""
CPU0_EXCLUDED="true"

if [[ -n "$PCORE_OVERRIDE" ]]; then
    validate_cpulist "$PCORE_OVERRIDE" "$VCPUS" "--pcore-cpus"
    PCORE_POOL="$PCORE_OVERRIDE"
    TOPOLOGY_SOURCE="override-pcore"
    if (( VCPUS == 1 )); then
        ENGINE_CPUS="0"
        CPU0_EXCLUDED="false"
    else
        ENGINE_CPUS="$(strip_cpu0 "$PCORE_POOL")"
        [[ -n "$ENGINE_CPUS" ]] || die "--pcore-cpus '${PCORE_POOL}' contains only CPU 0 on a ${VCPUS}-vCPU host (CPU 0 is reserved for IRQs)"
        CPU0_EXCLUDED="true"
    fi
elif [[ -z "$VCPUS_OVERRIDE" && -r /sys/devices/cpu_core/cpus && -r /sys/devices/cpu_atom/cpus ]]; then
    SYS_PCORE="$(tr -d '[:space:]' < /sys/devices/cpu_core/cpus)"
    SYS_ATOM="$(tr -d '[:space:]' < /sys/devices/cpu_atom/cpus)"
    if [[ -n "$SYS_PCORE" && -n "$SYS_ATOM" ]]; then
        validate_cpulist "$SYS_PCORE" "$VCPUS" "/sys/devices/cpu_core/cpus"
        validate_cpulist "$SYS_ATOM" "$VCPUS" "/sys/devices/cpu_atom/cpus"
        TOPOLOGY_SOURCE="sysfs-hybrid"
        PCORE_POOL="$SYS_PCORE"
        ENGINE_CPUS="$(strip_cpu0 "$SYS_PCORE")"
        [[ -n "$ENGINE_CPUS" ]] || { ENGINE_CPUS="$SYS_PCORE"; CPU0_EXCLUDED="false"; }
        VISION_CPUS="$SYS_ATOM"
    fi
fi

if [[ -z "$ENGINE_CPUS" ]]; then
    if (( VCPUS == 1 )); then
        PCORE_POOL="0"
        ENGINE_CPUS="0"
        VISION_CPUS="0"
        CPU0_EXCLUDED="false"
    elif (( VCPUS == 2 )); then
        PCORE_POOL="0-1"
        ENGINE_CPUS="1"
        VISION_CPUS="1"
        CPU0_EXCLUDED="true"
    elif (( VCPUS == 3 )); then
        PCORE_POOL="0-1"
        ENGINE_CPUS="1"
        VISION_CPUS="2"
        CPU0_EXCLUDED="true"
    elif (( VCPUS == 24 )); then
        # Standard 8P/16T + 8E hybrid desktop layout (e.g. 24-vCPU WSL2 host)
        PCORE_POOL="0-15"
        ENGINE_CPUS="1-15"
        VISION_CPUS="16-23"
    elif (( VCPUS == 32 )); then
        # Standard 8P/16T + 16E hybrid desktop layout
        PCORE_POOL="0-15"
        ENGINE_CPUS="1-15"
        VISION_CPUS="16-31"
    elif (( VCPUS == 20 )); then
        # Standard 6P/12T + 8E hybrid layout
        PCORE_POOL="0-11"
        ENGINE_CPUS="1-11"
        VISION_CPUS="12-19"
    elif (( VCPUS == 16 )); then
        PCORE_POOL="0-11"
        ENGINE_CPUS="1-11"
        VISION_CPUS="12-15"
    else
        vis_cnt=$(( VCPUS / 3 ))
        (( vis_cnt >= 1 )) || vis_cnt=1
        eng_hi=$(( VCPUS - vis_cnt - 1 ))
        (( eng_hi >= 1 )) || eng_hi=1
        vis_lo=$(( eng_hi + 1 ))
        PCORE_POOL="0-${eng_hi}"
        if (( eng_hi == 1 )); then
            ENGINE_CPUS="1"
        else
            ENGINE_CPUS="1-${eng_hi}"
        fi
        if (( vis_lo >= VCPUS - 1 )); then
            VISION_CPUS="$(( VCPUS - 1 ))"
        else
            VISION_CPUS="${vis_lo}-$(( VCPUS - 1 ))"
        fi
    fi
fi

if [[ -n "$VISION_OVERRIDE" ]]; then
    validate_cpulist "$VISION_OVERRIDE" "$VCPUS" "--vision-cpus"
    VISION_CPUS="$VISION_OVERRIDE"
elif [[ -z "$VISION_CPUS" ]]; then
    # Derive vision pool from remaining CPUs > max(ENGINE_CPUS), or highest vCPU fallback
    max_eng="$(expand_cpulist "$ENGINE_CPUS" | tail -n 1)"
    if (( max_eng + 1 < VCPUS )); then
        if (( max_eng + 1 == VCPUS - 1 )); then
            VISION_CPUS="$(( VCPUS - 1 ))"
        else
            VISION_CPUS="$(( max_eng + 1 ))-$(( VCPUS - 1 ))"
        fi
    else
        VISION_CPUS="$ENGINE_CPUS"
    fi
fi

# 3. Discover target PIDs if not provided (skip live pgrep in --dry-run unless requested)
if (( ${#PIDS[@]} == 0 && DRY_RUN == 0 )); then
    if command -v pgrep >/dev/null 2>&1; then
        while IFS= read -r p; do
            is_pos_int "$p" && PIDS+=("$p")
        done < <(pgrep -f "$PROCESS_PATTERN" 2>/dev/null || true)
    fi
fi

# 4. Build planned commands & optionally apply via taskset
COMMANDS=()
TARGETS_JSON=()
APPLIED_COUNT=0

if (( ${#PIDS[@]} == 0 )); then
    COMMANDS+=("taskset -cp ${ENGINE_CPUS} <engine_tid>")
    COMMANDS+=("taskset -cp ${VISION_CPUS} <vision_or_http_tid>")
else
    for pid in "${PIDS[@]}"; do
        if (( DRY_RUN == 1 )); then
            COMMANDS+=("taskset -acp ${ENGINE_CPUS} ${pid}")
            TARGETS_JSON+=("{\"pid\":${pid},\"mode\":\"dry-run\",\"engine_cpus\":\"$(json_escape "$ENGINE_CPUS")\",\"vision_cpus\":\"$(json_escape "$VISION_CPUS")\"}")
        else
            [[ -d "/proc/${pid}/task" ]] || die "PID ${pid} is not running or /proc/${pid}/task is inaccessible"
            command -v taskset >/dev/null 2>&1 || die "taskset command not found (install util-linux)"
            vol_before="$(awk '/^voluntary_ctxt_switches:/ {print $2}' "/proc/${pid}/status" 2>/dev/null || echo 0)"
            nonvol_before="$(awk '/^nonvoluntary_ctxt_switches:/ {print $2}' "/proc/${pid}/status" 2>/dev/null || echo 0)"
            eng_pinned=0
            vis_pinned=0
            for tdir in "/proc/${pid}/task"/*; do
                [[ -d "$tdir" ]] || continue
                tid="$(basename "$tdir")"
                tcomm="$(tr -d '\r\n' < "${tdir}/comm" 2>/dev/null || echo "")"
                if [[ "$tcomm" =~ (vision|http|uvicorn|gunicorn|sidecar|curl|grpc|metrics|prom) ]]; then
                    taskset -cp "$VISION_CPUS" "$tid" >/dev/null
                    COMMANDS+=("taskset -cp ${VISION_CPUS} ${tid} # ${tcomm}")
                    vis_pinned=$(( vis_pinned + 1 ))
                else
                    taskset -cp "$ENGINE_CPUS" "$tid" >/dev/null
                    COMMANDS+=("taskset -cp ${ENGINE_CPUS} ${tid} # ${tcomm}")
                    eng_pinned=$(( eng_pinned + 1 ))
                fi
                APPLIED_COUNT=$(( APPLIED_COUNT + 1 ))
            done
            vol_after="$(awk '/^voluntary_ctxt_switches:/ {print $2}' "/proc/${pid}/status" 2>/dev/null || echo 0)"
            nonvol_after="$(awk '/^nonvoluntary_ctxt_switches:/ {print $2}' "/proc/${pid}/status" 2>/dev/null || echo 0)"
            TARGETS_JSON+=("{\"pid\":${pid},\"mode\":\"applied\",\"engine_threads\":${eng_pinned},\"vision_threads\":${vis_pinned},\"voluntary_ctxt_before\":${vol_before},\"voluntary_ctxt_after\":${vol_after},\"nonvoluntary_ctxt_before\":${nonvol_before},\"nonvoluntary_ctxt_after\":${nonvol_after}}")
        fi
    done
fi

GUIDANCE="Exclude vCPU 0 (IRQ hotspot) from strata-host/strata-stage/strata-hand; monitor nonvoluntary_ctxt_switches in /proc/<PID>/status during steady decode to verify zero P-core/E-core thread migration."

if (( JSON_OUT == 1 )); then
    printf '{'
    printf '"vcpus":%d,' "$VCPUS"
    printf '"topology_source":"%s",' "$(json_escape "$TOPOLOGY_SOURCE")"
    printf '"pcore_pool":"%s",' "$(json_escape "$PCORE_POOL")"
    printf '"engine_cpus":"%s",' "$(json_escape "$ENGINE_CPUS")"
    printf '"vision_cpus":"%s",' "$(json_escape "$VISION_CPUS")"
    printf '"cpu0_excluded":%s,' "$CPU0_EXCLUDED"
    printf '"process_pattern":"%s",' "$(json_escape "$PROCESS_PATTERN")"
    printf '"dry_run":%s,' "$( (( DRY_RUN == 1 )) && echo true || echo false )"
    printf '"applied_threads":%d,' "$APPLIED_COUNT"
    printf '"commands":['
    for i in "${!COMMANDS[@]}"; do
        (( i > 0 )) && printf ','
        printf '"%s"' "$(json_escape "${COMMANDS[$i]}")"
    done
    printf '],'
    printf '"targets":['
    for i in "${!TARGETS_JSON[@]}"; do
        (( i > 0 )) && printf ','
        printf '%s' "${TARGETS_JSON[$i]}"
    done
    printf '],'
    printf '"context_switch_guidance":"%s",' "$(json_escape "$GUIDANCE")"
    if (( PRINT_WIN_GUIDE == 1 )); then
        win_txt="$(print_windows_power_guide_text)"
        printf '"windows_power_guide":"%s"' "$(json_escape "$win_txt")"
    else
        printf '"windows_power_guide_available":true'
    fi
    printf '}\n'
else
    printf 'ampere_host_affinity_tune: vcpus=%d source=%s pcore_pool=%s engine_cpus=%s vision_cpus=%s cpu0_excluded=%s dry_run=%d\n' \
        "$VCPUS" "$TOPOLOGY_SOURCE" "$PCORE_POOL" "$ENGINE_CPUS" "$VISION_CPUS" "$CPU0_EXCLUDED" "$DRY_RUN"
    printf 'Guidance: %s\n' "$GUIDANCE"
    for cmd in "${COMMANDS[@]}"; do
        printf '  %s\n' "$cmd"
    done
    if (( PRINT_WIN_GUIDE == 1 )); then
        printf '\n'
        print_windows_power_guide_text
    fi
fi
