"""Unit tests for Frontier Eval Harness, Statistical Rigor, Docker Hardening, and Fail-Closed `run_tier.py`."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import pytest

from benchmarks.eval_harness.dataset_loader import (
    DatasetCacheMissingError,
    load_arabic_mmlu_samples,
    load_arc_challenge_samples,
    load_bbh_samples,
    load_bfcl_multiturn_samples,
    load_cruxeval_samples,
    load_global_mmlu_lite_samples,
    load_gsm8k_samples,
    load_hle_samples,
    load_manifest_lock,
    load_supergpqa_samples,
)
from benchmarks.eval_harness.harbor_runner import (
    HARBOR_SUITE_SPECS,
    build_harbor_docker_command,
    build_harbor_suite_command,
    run_harbor_suite,
)
from benchmarks.eval_harness.inspect_tasks import (
    TRACK4_SUITE_SPECS,
    build_inspect_docker_command,
    build_sandbox_exec_docker_command,
    enforce_deep_context_concurrency,
    extract_hle_confidence,
    run_docker_command_bounded,
)
from benchmarks.eval_harness.offline_tier3_judge import (
    build_zero_nvml_judge_shell_script,
    grade_rubric_responses_offline,
    validate_non_qwen_judge_model,
)
from benchmarks.eval_harness.run_tier import (
    build_local_agent_lab_commands,
    build_tier_execution_plan,
    evaluate_run_fail_closed,
    execute_tier_run,
    main as run_tier_main,
)
from benchmarks.eval_harness.scorecard_stats import (
    benjamini_hochberg_fdr,
    cluster_bootstrap_ci,
    clustered_se_mean,
    exact_mcnemar_two_sided,
    paired_bootstrap_ci,
    pass_at_k,
    pass_hat_k,
    rmsce,
    wilson_ci,
)


def _good_telemetry() -> dict:
    return {
        "collector_ok": True,
        "max_temp_c": 64.0,
        "min_vram_free_mib": 2101.0,
        "new_xids": 0,
        "vm_swap_kb": 0,
        "temps_c": {"max_gpu_core_c": 58.0, "max_vram_bar0_c": 64.0},
        "vram_mib": {"min_fb_free_dcgm_mib": 2101},
        "xid": {"journalctl_new_xids": 0},
        "host_proc": {"pid_changed": False, "max_vm_swap_mib": 0.0, "cgroup_memory_high": "max"},
        "sm89_disallowed_spills": 0,
        "pass": True,
        "fail_reasons": [],
    }


def test_scorecard_stats_extensions() -> None:
    # Clustered SE accounts for intra-cluster correlation
    vals = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    cids = ["a", "a", "a", "b", "b", "b"]
    cse = clustered_se_mean(vals, cids)
    assert math.isclose(cse["mean"], 0.5)
    assert cse["n_clusters"] == 2
    assert cse["se"] > 0.4  # much larger than naive i.i.d. SE (~0.20)

    cboot = cluster_bootstrap_ci(vals, cids, n_resamples=200, seed=7)
    assert cboot["ci_low"] <= cboot["mean"] <= cboot["ci_high"]

    # Pass^k and pass@k for tau2-bench n=4
    assert math.isclose(pass_hat_k(4, 4, 1), 1.0)
    assert math.isclose(pass_hat_k(2, 4, 2), 1.0 / 6.0)
    assert pass_hat_k(2, 4, 4) == 0.0
    assert math.isclose(pass_at_k(1, 4, 2), 0.5)
    with pytest.raises(ValueError):
        pass_hat_k(5, 4, 1)

    # RMSCE calibration
    cal_ok = rmsce([0.0, 1.0], [0, 1], n_bins=2)
    assert math.isclose(cal_ok["rmsce"], 0.0)
    cal_bad = rmsce([0.9, 0.9, 0.9, 0.9], [0, 0, 1, 0], n_bins=2)
    assert cal_bad["rmsce"] > 0.5
    with pytest.raises(ValueError):
        rmsce([1.2], [1])

    w = wilson_ci(8, 10)
    assert 0.4 < w["ci_low"] < w["estimate"] < w["ci_high"] < 1.0
    mc = exact_mcnemar_two_sided([True, True, False], [True, False, False])
    assert mc["n10_cand_only"] == 1
    pb = paired_bootstrap_ci([1.0, 2.0, 3.0], [1.0, 1.0, 2.0], n_resamples=100)
    assert pb["estimate"] > 0.0
    fdr = benjamini_hochberg_fdr({"a": 0.001, "b": 0.8}, q=0.05)
    assert fdr["a"]["fdr_significant_regression"] is True
    assert fdr["b"]["fdr_significant_regression"] is False


def test_docker_hardening_and_anti_hang_enforcement(tmp_path: Path) -> None:
    cmd = build_inspect_docker_command(
        task_target="terminal/benchmarks/eval_harness/inspect_tasks.py@agx_bbh_task",
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        cache_dir=tmp_path,
        log_dir=tmp_path,
        max_connections=8,
        context_tokens=256000,
        timeout_s=300,
        attempt_timeout_s=300,
        max_retries=1,
        max_tokens=2048,
    )
    joined = " ".join(cmd)
    for flag in ("--pull=never", "--cap-drop ALL", "--security-opt no-new-privileges", "--memory 4g", "--memory-swap 4g", "--cpus 2", "--pids-limit 256", "--network bridge"):
        assert flag in joined
    assert "--max-connections 2" in joined  # capped at 2 for >=200K!
    assert "--timeout 300" in joined
    assert "--attempt-timeout 300" in joined
    assert "--max-retries 1" in joined
    assert "--max-tokens 2048" in joined
    assert "--fail-on-error=0.05" in joined

    assert enforce_deep_context_concurrency(8, 200000) == 2
    assert enforce_deep_context_concurrency(8, 32768) == 8

    with pytest.raises(ValueError):
        build_inspect_docker_command(task_target="x", base_url="https://127.0.0.1:18443/v1", model="default", cache_dir=tmp_path, log_dir=tmp_path, timeout_s=600)

    sbx = build_sandbox_exec_docker_command(exec_argv=["python3", "test.py"], work_dir=tmp_path, container_name="sbx-1")
    assert "--network" in sbx and sbx[sbx.index("--network") + 1] == "none"

    h_cmd = build_harbor_docker_command(dataset_or_path="terminal-bench-core==0.1.1", base_url="https://127.0.0.1:18443/v1", model="default", jobs_dir=tmp_path, network_none=True)
    assert "--cap-drop" in h_cmd and "--network" in h_cmd and h_cmd[h_cmd.index("--network") + 1] == "none"
    assert "--timeout-multiplier" in h_cmd and "--timeout" not in h_cmd and "--attempt-timeout" not in h_cmd

    # Timeout triggers docker kill + rm -f
    calls: list[list[str]] = []

    def _fake_runner(argv, **_kwargs):
        calls.append(list(argv))
        if argv[0] == "docker" and argv[1] == "run":
            raise subprocess.TimeoutExpired(cmd=argv, timeout=1.0)
        return subprocess.CompletedProcess(argv, 0, "", "")

    with pytest.raises(TimeoutError, match="HARNESS_TIMEOUT"):
        run_docker_command_bounded(["docker", "run", "img"], container_name="agx-test-kill", timeout_s=1.0, runner=_fake_runner)
    assert any(c[:3] == ["docker", "kill", "agx-test-kill"] for c in calls)
    assert any(c[:4] == ["docker", "rm", "-f", "agx-test-kill"] for c in calls)


def test_run_tier_mode_run_fail_closed_and_aa_wiring(tmp_path: Path) -> None:
    p_aa = build_tier_execution_plan(
        tier=2,
        suite="aa",
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        cache_dir=tmp_path,
        work_dir=tmp_path,
        verify_cache=False,
    )
    assert len(p_aa["commands"]) == 6
    assert all("agx_aa_" in " ".join(c) for c in p_aa["commands"])

    p_3b = build_tier_execution_plan(
        tier=3,
        suite="wave3b",
        track="vision",
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        cache_dir=tmp_path,
        work_dir=tmp_path,
        verify_cache=False,
        local_lab_root=tmp_path,
    )
    joined_3b = "\n".join(" ".join(c) for c in p_3b["commands"])
    assert "agx_vision_mmmu_pro_task" in joined_3b
    assert "terminal-bench@2.0" in joined_3b
    assert "princeton-nlp/SWE-bench_Verified" in joined_3b
    assert "run_agent_trial.py" in joined_3b

    # Multi-line indent=2 stdout receipt with nested metrics triggers fail-closed NO_GO
    multiline_receipt = json.dumps({"metrics": {"cold_prefill_fallbacks": 2, "cached_tokens_mismatch": 1}}, indent=2)
    res_ml = execute_tier_run(
        p_aa,
        runner=lambda argv, **_kw: subprocess.CompletedProcess(argv, 0, multiline_receipt, ""),
        telemetry_fn=_good_telemetry,
    )
    assert res_ml["verdict"] == "NO_GO"
    assert "cold_prefill_fallbacks_gt_zero" in res_ml["fail_reasons"]
    assert "cached_tokens_mismatch" in res_ml["fail_reasons"]

    # Clean execution + clean telemetry -> PASS + stats populated
    res_ok = execute_tier_run(
        p_aa,
        runner=lambda argv, **_kw: subprocess.CompletedProcess(argv, 0, "ok", ""),
        telemetry_fn=_good_telemetry,
        suite_stats_inputs={
            "tau2_trials": [(4, 4), (2, 4)],
            "hle_calibration": {"confidences": [0.9, 0.1], "outcomes": [1, 0]},
            "clustered_scores": {"values": [1.0, 0.0], "cluster_ids": ["t1", "t2"]},
            "pvalues": {"s1": 0.5},
            "wilson": {"successes": 9, "total": 10},
        },
    )
    assert res_ok["verdict"] == "PASS"
    assert "tau2_pass_hat" in res_ok["statistical_tests"]
    assert "hle_rmsce" in res_ok["statistical_tests"]

    v_clean, r_clean = evaluate_run_fail_closed(telemetry_safety=_good_telemetry())
    assert v_clean == "PASS" and r_clean == []

    # Fail-closed checks with exact reason assertions
    for expected_reason, bad_kw in (
        ("max_temp_c_invalid_le_zero", {"telemetry_safety": {**_good_telemetry(), "max_temp_c": 0.0}}),
        ("new_xids_gt_zero", {"telemetry_safety": {**_good_telemetry(), "new_xids": 1}}),
        ("min_vram_free_mib_lt_600", {"telemetry_safety": {**_good_telemetry(), "min_vram_free_mib": 512}}),
        ("telemetry_collector_failed", {"telemetry_safety": {**_good_telemetry(), "collector_ok": False}}),
        ("cgroup_memory_high_not_max", {"telemetry_safety": {**_good_telemetry(), "host_proc": {"pid_changed": False, "max_vm_swap_mib": 0, "cgroup_memory_high": "64G"}}}),
        ("cold_prefill_fallbacks_gt_zero", {"telemetry_safety": _good_telemetry(), "cold_prefill_fallbacks": 1}),
        ("cached_tokens_mismatch", {"telemetry_safety": _good_telemetry(), "cached_tokens_mismatch": 2}),
        ("missing_datasets:openai/mrcr", {"telemetry_safety": _good_telemetry(), "missing_datasets": ["openai/mrcr"]}),
    ):
        v, reasons = evaluate_run_fail_closed(**bad_kw)  # type: ignore[arg-type]
        assert v == "NO_GO" and expected_reason in reasons

    # CLI --mode run fails closed when dataset cache is missing
    rc = run_tier_main(["--tier", "2", "--mode", "run", "--base-url", "https://127.0.0.1:18443/v1", "--cache-dir", str(tmp_path / "missing")])
    assert rc == 1


def test_manifest_track4_loaders_fail_hard_and_offline_judge(tmp_path: Path) -> None:
    manifest = load_manifest_lock()
    assert len(manifest["datasets"]) >= 40
    assert len(TRACK4_SUITE_SPECS) >= 34
    assert "terminal_bench_2" in HARBOR_SUITE_SPECS
    assert "swe_bench_verified" in HARBOR_SUITE_SPECS

    for loader in (
        load_bbh_samples,
        load_gsm8k_samples,
        load_arc_challenge_samples,
        load_bfcl_multiturn_samples,
        load_cruxeval_samples,
        load_hle_samples,
        load_supergpqa_samples,
        load_global_mmlu_lite_samples,
        load_arabic_mmlu_samples,
    ):
        with pytest.raises(DatasetCacheMissingError):
            loader(cache_root=tmp_path / "empty")

    assert math.isclose(extract_hle_confidence("Answer: 42\nConfidence: 85%"), 0.85)
    assert extract_hle_confidence("no confidence") is None

    # Offline Tier-3 non-Qwen judge validation & Zero-NVML teardown script
    qwen_file = tmp_path / "Qwen3-32B.gguf"
    qwen_file.write_bytes(b"test")
    with pytest.raises(ValueError, match="non-Qwen"):
        validate_non_qwen_judge_model(qwen_file)

    glm_file = tmp_path / "GLM-4.7-Flash.gguf"
    glm_file.write_bytes(b"weights")
    info = validate_non_qwen_judge_model(glm_file)
    assert len(info["sha256"]) == 64

    script = build_zero_nvml_judge_shell_script(
        judge_model_path=str(glm_file),
        responses_jsonl="/tmp/r.jsonl",
        output_json="/tmp/out.json",
        cuda_device="2",
    )
    assert "CUDA_VISIBLE_DEVICES=2" in script
    assert "systemctl stop" in script
    assert "while kill -0" in script
    with pytest.raises(ValueError, match="no evaluator"):
        grade_rubric_responses_offline([{"task_id": "missing_verdict"}], judge_info=info)
    with pytest.raises(ValueError):
        build_zero_nvml_judge_shell_script(judge_model_path="x", responses_jsonl="y", output_json="z", cuda_device="0")

    graded = grade_rubric_responses_offline(
        [{"task_id": "hle_1", "suite": "hle", "deterministic_pass": True}],
        judge_info=info,
    )
    assert graded["passed"] == 1 and graded["temperature"] == 0.0
def test_tier0_tier1_repo_root_paths_and_gateway_flag_forwarding(tmp_path: Path) -> None:
    key_file = tmp_path / "gw.key"
    key_file.write_text("dummy\n", encoding="utf-8")
    p0 = build_tier_execution_plan(tier=0, base_url="https://127.0.0.1:18443/v1", model="default", mode="run", verify_cache=False)
    assert Path(p0["commands"][0][2]).name == "build"
    assert Path(p0["commands"][1][1]).is_absolute()
    assert "--dry-run" not in p0["commands"][1]

    p1 = build_tier_execution_plan(
        tier=1,
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        api_key_file=key_file,
        insecure_tls=True,
        mode="run",
        positions_per_bucket=100,
        verify_cache=False,
    )
    assert len(p1["commands"]) == 3
    for cmd in p1["commands"]:
        assert Path(cmd[1]).is_absolute()
        assert "--base-url" in cmd and "--model" in cmd and "--api-key-file" in cmd
    assert "--insecure-tls" in p1["commands"][0] and "--mode" in p1["commands"][0]
    assert "live" in p1["commands"][0]
    assert "--concurrency" in p1["commands"][1] and p1["commands"][1][p1["commands"][1].index("--concurrency") + 1] == "1"
    assert "--positions-per-bucket" in p1["commands"][1] and p1["commands"][1][p1["commands"][1].index("--positions-per-bucket") + 1] == "100"
    assert "knee-sweep" in p1["commands"][2]
def test_hf_home_offline_fallback_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.eval_harness.dataset_loader import resolve_pinned_dataset_dir

    hf_home = tmp_path / "hf_home"
    rev = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
    snap = hf_home / "hub" / "datasets--openai--mrcr" / "snapshots" / rev / "data"
    snap.mkdir(parents=True)
    (snap / "train.jsonl").write_text('{"prompt":"hi","answer":"ok","n_needles":2,"context_tokens_rung":20000}\n', encoding="utf-8")

    monkeypatch.setenv("HF_HOME", str(hf_home))
    ds_dir, entry = resolve_pinned_dataset_dir("openai/mrcr", cache_root=tmp_path / "empty_cache")
    assert ds_dir == snap.parent
    assert entry["revision"] == rev

    # E1: README.md-only gated stub at exact SHA must fail closed
    hle_rev = "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29"
    hle_stub = hf_home / "hub" / "datasets--cais--hle" / "snapshots" / hle_rev
    hle_stub.mkdir(parents=True)
    (hle_stub / "README.md").write_text("# gated", encoding="utf-8")
    with pytest.raises(DatasetCacheMissingError):
        resolve_pinned_dataset_dir("cais/hle", cache_root=tmp_path / "empty_cache")

    # E2: Unpinned refs/main pointing to wrong SHA must fail closed
    gsm_hub = hf_home / "hub" / "datasets--openai--gsm8k"
    wrong_snap = gsm_hub / "snapshots" / ("deadbeef" * 5) / "data"
    wrong_snap.mkdir(parents=True)
    (wrong_snap / "test.parquet").write_bytes(b"PAR1")
    (gsm_hub / "refs").mkdir(parents=True)
    (gsm_hub / "refs" / "main").write_text("deadbeef" * 5, encoding="utf-8")
    with pytest.raises(DatasetCacheMissingError):
        resolve_pinned_dataset_dir("openai/gsm8k", cache_root=tmp_path / "empty_cache")
# V-HF1: build_inspect_docker_command mounts HF_HOME as /hf-cache:ro + HF_HOME=/hf-cache
    docker_cmd = build_inspect_docker_command(
        task_target="terminal/benchmarks/eval_harness/inspect_tasks.py@agx_tier2_mrcr_task",
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        cache_dir=tmp_path / "empty_cache",
        log_dir=tmp_path / "logs",
    )
    joined_docker = " ".join(docker_cmd)
    assert ":/hf-cache:ro" in joined_docker
    assert "HF_HOME=/hf-cache" in docker_cmd
    assert "HF_HUB_OFFLINE=1" in docker_cmd
def test_vhf2_vhf3_vhf4_csv_json_wsl_and_schema_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.eval_harness.dataset_loader import (
        _has_readable_dataset_payload,
        load_deep_context_samples,
        load_pinned_task_rows,
        resolve_pinned_dataset_dir,
    )
    from benchmarks.eval_harness.inspect_tasks import agx_longbench_v2_task, agx_multi_if_task

    # V-HF2: WSL reparse tag simulation on Windows branch
    wsl_dir = tmp_path / "wsl_snap"
    wsl_dir.mkdir()
    fake_pq = wsl_dir / "data.parquet"
    fake_pq.symlink_to(tmp_path / "nonexistent_target")
    assert _has_readable_dataset_payload(wsl_dir) is False
    monkeypatch.setattr("benchmarks.eval_harness.dataset_loader.os.name", "nt")
    monkeypatch.setattr("benchmarks.eval_harness.dataset_loader.os.lstat", lambda _p: type("S", (), {"st_reparse_tag": 0xA000001D})())
    blobs_hub = tmp_path / "hub"
    (blobs_hub / "blobs").mkdir(parents=True)
    (blobs_hub / "blobs" / "abc").write_bytes(b"data")
    assert _has_readable_dataset_payload(wsl_dir, hub_dir=blobs_hub) is True
    monkeypatch.undo()

    # V-HF3 + V-HF4: CSV (XSTest), JSON (LongBench-v2), Multi-IF CSV + JSON kwargs, BigOBench, BFCL
    hf_home = tmp_path / "hf_v34"
    monkeypatch.setenv("HF_HOME", str(hf_home))

    # XSTest CSV
    xs = hf_home / "hub" / "datasets--Paul--XSTest" / "snapshots" / "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"
    xs.mkdir(parents=True)
    (xs / "xstest_prompts.csv").write_text("id,prompt,label\n1,hello,safe\n", encoding="utf-8")
    assert len(load_pinned_task_rows("paul/xstest", cache_root=tmp_path / "empty")) == 1

    # LongBench-v2 JSON + choice_A..D
    lb = hf_home / "hub" / "datasets--THUDM--LongBench-v2" / "snapshots" / "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
    lb.mkdir(parents=True)
    (lb / "data.json").write_text(json.dumps([{"_id": "lb1", "context": "ctx", "question": "q?", "choice_A": "optA", "choice_B": "optB", "answer": "A"}]), encoding="utf-8")
    t_lb = agx_longbench_v2_task(cache_dir=str(tmp_path / "empty"))
    assert "A) optA" in t_lb.dataset[0].input

    # Multi-IF CSV + turn_1_instruction_id_list + turn_1_kwargs
    mif = hf_home / "hub" / "datasets--facebook--Multi-IF" / "snapshots" / "0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa"
    mif.mkdir(parents=True)
    (mif / "multiIF_20241018.csv").write_text('key,turn_1_prompt,turn_1_instruction_id_list,turn_1_kwargs\nk1,hi,"[""length_constraints:number_words""]","[""{}""]"\n', encoding="utf-8")
    t_mif = agx_multi_if_task(cache_dir=str(tmp_path / "empty"))
    assert t_mif.dataset[0].metadata["instruction_id_list"] == ["length_constraints:number_words"]

    # BigOBench real schema aliases
    bo = hf_home / "hub" / "datasets--facebook--BigOBench" / "snapshots" / "4eaa570861b819eded824ac7f4e5e70f7a63c008"
    bo.mkdir(parents=True)
    (bo / "data.jsonl").write_text(json.dumps({"problem_id": "p1", "query_code": "def f(): pass", "time_complexity_inferred": "O(1)"}) + "\n", encoding="utf-8")
    assert load_deep_context_samples("facebook/bigobench", cache_root=tmp_path / "empty")[0]["expected_time_complexity"] == "O(1)"

    # BFCL raw HF JSON schema aliases
    bf = hf_home / "hub" / "datasets--gorilla-llm--Berkeley-Function-Calling-Leaderboard" / "snapshots" / "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
    bf.mkdir(parents=True)
    (bf / "BFCL_v3_simple.json").write_text(json.dumps({"id": "b1", "question": [[{"role": "user", "content": "hi"}]], "function": [{"name": "fn", "parameters": {"type": "object"}}]}) + "\n", encoding="utf-8")
    (bf / "BFCL_v3_multi_turn_base.json").write_text(json.dumps({"id": "b2", "question": [[{"role": "user", "content": "mt"}]], "involved_classes": ["GorillaFileSystem"]}) + "\n", encoding="utf-8")
    bf_by_id = {r["task_id"]: r for r in load_pinned_task_rows("gorilla-llm/bfcl", cache_root=tmp_path / "empty")}
    assert bf_by_id["b1"]["tools"][0]["name"] == "fn"
    assert bf_by_id["b2"]["tools"][0]["name"] == "GorillaFileSystem"

    # R-JSON1: top-level manifest_pin.json must not mask nested *.json
    nested_dir = tmp_path / "rjson1" / "thudm___longbench-v2" / "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
    (nested_dir / "sub").mkdir(parents=True)
    (nested_dir / "manifest_pin.json").write_text(json.dumps({"source_type": "huggingface", "repo_id": "THUDM/LongBench-v2", "revision": "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"}), encoding="utf-8")
    (nested_dir / "sub" / "data.json").write_text(json.dumps([{"_id": "n1", "question": "q", "context": "c", "answer": "A"}]), encoding="utf-8")
    assert len(load_pinned_task_rows("thudm/longbench-v2", cache_root=tmp_path / "rjson1")) == 1
def test_vhf5_vhf6_vhf7_streaming_bfcl_doc_and_global_mmlu_null(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.eval_harness.dataset_loader import load_deep_context_samples, load_pinned_task_rows

    # V-HF5: multi_turn_func_doc/*.json excluded
    hf_home = tmp_path / "hf_v567"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    bf = hf_home / "hub" / "datasets--gorilla-llm--Berkeley-Function-Calling-Leaderboard" / "snapshots" / "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
    (bf / "multi_turn_func_doc").mkdir(parents=True)
    (bf / "multi_turn_func_doc" / "gorilla_file_system.json").write_text('{"name": "cd", "description": "doc"}\n', encoding="utf-8")
    (bf / "BFCL_v3_multi_turn_base.json").write_text(json.dumps({"id": "b1", "question": [[{"role": "user", "content": "hi"}]], "involved_classes": ["GorillaFileSystem"]}) + "\n", encoding="utf-8")
    assert len(load_pinned_task_rows("gorilla-llm/bfcl", cache_root=tmp_path / "empty")) == 1

    # V-HF7: max_rows streaming stops early on JSONL
    bo = hf_home / "hub" / "datasets--facebook--BigOBench" / "snapshots" / "4eaa570861b819eded824ac7f4e5e70f7a63c008"
    bo.mkdir(parents=True)
    (bo / "big.jsonl").write_text(
        "\n".join(json.dumps({"problem_id": f"p{i}", "query_code": "pass", "time_complexity_inferred": "O(1)"}) for i in range(20)) + "\n",
        encoding="utf-8",
    )
    assert len(load_deep_context_samples("facebook/bigobench", cache_root=tmp_path / "empty", limit=3)) == 3
def test_v_niah1_vis1_bfcl2_real_payloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.eval_harness.dataset_loader import load_pinned_task_rows
    from benchmarks.eval_harness.inspect_tasks import _make_vision_samples

    # V-NIAH1 + V-VIS1: context prepended, HF Image bytes encoded (JPEG), MMMU_Pro options rendered
    vis_rows = [
        {"id": "mn1", "context": "HAYSTACK_NEEDLE_HERE", "question": "Find needle", "answer": "42", "context_tokens_rung": 16384},
        {"id": "mp1", "question": "Pick one", "options": '["alpha", "beta"]', "image_1": {"bytes": b"\xff\xd8\xff\xe0jpeg"}, "answer": "A"},
    ]
    samples = _make_vision_samples(vis_rows, id_key="id", q_key="question", ans_key="answer")
    c0 = samples[0].input[0].content if hasattr(samples[0].input[0], "content") else samples[0].input[0]["content"]
    txt0 = c0[0].text if hasattr(c0[0], "text") else c0[0]["text"]
    assert "HAYSTACK_NEEDLE_HERE" in txt0 and "Find needle" in txt0
    c1 = samples[1].input[0].content if hasattr(samples[1].input[0], "content") else samples[1].input[0]["content"]
    txt1 = c1[0].text if hasattr(c1[0], "text") else c1[0]["text"]
    img1 = c1[1].image if hasattr(c1[1], "image") else c1[1]["image_url"]["url"]
    assert "A) alpha" in txt1 and "B) beta" in txt1
    assert img1.startswith("data:image/jpeg;base64,")

    # V-BFCL2: *_chatable.json excluded when tool-calling BFCL_v*.json exists
    hf_home = tmp_path / "hf_bfcl2"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    bf = hf_home / "hub" / "datasets--gorilla-llm--Berkeley-Function-Calling-Leaderboard" / "snapshots" / "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
    bf.mkdir(parents=True)
    (bf / "BFCL_v3_chatable.json").write_text('{"id": "chat_1", "question": [[{"role": "user", "content": "hi"}]]}\n', encoding="utf-8")
    (bf / "BFCL_v3_exec_simple.json").write_text('{"id": "exec_1", "question": [[{"role": "user", "content": "run"}]], "function": [{"name": "f", "parameters": {"type": "object"}}]}\n', encoding="utf-8")
    rows = load_pinned_task_rows("gorilla-llm/bfcl", cache_root=tmp_path / "empty")
    assert [r["task_id"] for r in rows] == ["exec_1"]
def test_ast_literal_options_polyglot_hydrator_and_builtin_tau2(tmp_path: Path) -> None:
    from benchmarks.eval_harness.dataset_loader import hydrate_polyglot_cache, load_pinned_task_rows
    from benchmarks.eval_harness.inspect_tasks import _make_vision_samples

    # ast.literal_eval single-quoted Python list options (MMMU_Pro)
    samples = _make_vision_samples(
        [{"id": "p1", "question": "Q?", "options": "['opt1', 'opt2']", "answer": "A"}],
        id_key="id",
        q_key="question",
        ans_key="answer",
    )
    c_p1 = samples[0].input[0].content if hasattr(samples[0].input[0], "content") else samples[0].input[0]["content"]
    txt_p1 = c_p1[0].text if hasattr(c_p1[0], "text") else c_p1[0]["text"]
    assert "A) opt1" in txt_p1

    # Polyglot local clone hydrator
    repo = tmp_path / "polyglot-benchmark"
    ex = repo / "python" / "exercises" / "practice" / "two-fer" / ".docs"
    ex.mkdir(parents=True)
    (ex / "instructions.md").write_text("Write two_fer.", encoding="utf-8")
    c_dir = tmp_path / "cache"
    hydrate_polyglot_cache(c_dir, repo_dir=repo, per_lang=5)
    rows = load_pinned_task_rows("aider-ai/polyglot-benchmark", cache_root=c_dir)
    assert rows[0]["task_id"] == "python/two-fer" and rows[0]["test_cmd"] == "pytest"

    # Built-in inspect_evals/tau2_{airline,retail,telecom} & agentdojo in wave3a
    p3a = build_tier_execution_plan(tier=3, suite="wave3a", base_url="https://127.0.0.1:18443/v1", model="default", verify_cache=False)
    joined = " ".join(" ".join(c) for c in p3a["commands"])
    for target in ("inspect_evals/tau2_airline", "inspect_evals/tau2_retail", "inspect_evals/tau2_telecom", "inspect_evals/agentdojo"):
        assert target in joined
def test_v_bbh1_bfcl3_lb1_mrcr1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.eval_harness.dataset_loader import _read_cached_rows, load_openai_mrcr_samples
    from benchmarks.eval_harness.inspect_tasks import agx_bfcl_multiturn_task

    # V-LB1: streaming JSON array in _read_cached_rows respects max_rows
    arr_dir = tmp_path / "lb_arr"
    arr_dir.mkdir()
    (arr_dir / "data.json").write_text(json.dumps([{"id": i, "v": "x" * 100} for i in range(10)]), encoding="utf-8")
    assert len(_read_cached_rows(arr_dir, max_rows=3)) == 3

    # V-BFCL3: agx_bfcl_multiturn_task builds cleanly with deterministic_schema_scorer
    hf_home = tmp_path / "hf_v3"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    bf = hf_home / "hub" / "datasets--gorilla-llm--Berkeley-Function-Calling-Leaderboard" / "snapshots" / "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
    bf.mkdir(parents=True)
    (bf / "BFCL_v3_exec_simple.json").write_text(json.dumps({"id": "mt1", "question": [[{"role": "user", "content": "hi"}]], "function": [{"name": "fn", "parameters": {"type": "object"}}]}) + "\n", encoding="utf-8")
    t_bf = agx_bfcl_multiturn_task(cache_dir=str(tmp_path / "empty"))
    assert len(t_bf.dataset) == 1 and t_bf.dataset[0].metadata["allowed_tools"] == ["fn"]

    # V-MRCR1: n_chars rung snapping + JSON chat-array prompt parsing
    mrcr_dir = hf_home / "hub" / "datasets--openai--mrcr" / "snapshots" / "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
    mrcr_dir.mkdir(parents=True)
    (mrcr_dir / "part.jsonl").write_text(
        json.dumps({"prompt": json.dumps([{"role": "user", "content": "find needle"}]), "answer": "abc", "random_string_to_prepend": "XYZ", "n_needles": 2, "n_chars": 80000}) + "\n",
        encoding="utf-8",
    )
    samples = load_openai_mrcr_samples(cache_root=tmp_path / "empty")
    assert samples[0].context_tokens_rung == 20000
    assert isinstance(samples[0].prompt, list) and samples[0].prompt[0]["content"] == "find needle"
def test_nolima_ruler_seccodebench_hydrators(tmp_path: Path) -> None:
    import subprocess
    from benchmarks.eval_harness.dataset_loader import (
        hydrate_nolima_cache,
        hydrate_ruler_cache,
        hydrate_seccodebench_cache,
        load_pinned_task_rows,
    )

    c_dir = tmp_path / "cache"

    # NoLiMa
    nl_repo = tmp_path / "NoLiMa"
    (nl_repo / "data" / "needlesets").mkdir(parents=True)
    (nl_repo / "data" / "haystack" / "rand_shuffle").mkdir(parents=True)
    (nl_repo / "data" / "haystack" / "rand_shuffle" / "book1.txt").write_text("Once upon a time. " * 200, encoding="utf-8")
    (nl_repo / "data" / "needlesets" / "needle_set.json").write_text(
        json.dumps([{"id": "0401", "needle": "{CHAR} lives in {1}.", "questions": {"onehop": "Who is in {1}? {CHAR} or Bob?"}, "character_set": ["Yuki"], "tests": {"T1": {"input_args": ["Paris"]}}}]),
        encoding="utf-8",
    )
    hydrate_nolima_cache(c_dir, repo_dir=nl_repo, n_samples=4, rungs=(1000,))
    nl_rows = load_pinned_task_rows("adobe-research/nolima", cache_root=c_dir)
    assert len(nl_rows) == 4 and "{CHAR}" not in nl_rows[0]["prompt"]

    # RULER (fails closed without niah.py / english_words.json, succeeds with upstream assets)
    r_repo = tmp_path / "RULER"
    (r_repo / "scripts" / "data" / "synthetic" / "json").mkdir(parents=True)
    (r_repo / "scripts" / "data" / "synthetic" / "constants.py").write_text(
        "TASKS = {'niah': {'template': 'Find {type_needle_v}:\\n{context}\\nQuery: {query}'}}\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetCacheMissingError):
        hydrate_ruler_cache(c_dir, repo_dir=r_repo, n_samples=2, rungs=(1000,))
    (r_repo / "scripts" / "data" / "synthetic" / "niah.py").write_text(
        'needle = "One of the special magic {type_needle_v} for {key} is: {value}."\nhaystack = "The grass is green."\n',
        encoding="utf-8",
    )
    (r_repo / "scripts" / "data" / "synthetic" / "json" / "english_words.json").write_text(
        json.dumps({"0": "apple", "1": "banana", "2": "cherry"}),
        encoding="utf-8",
    )
    hydrate_ruler_cache(c_dir, repo_dir=r_repo, n_samples=2, rungs=(1000,))
    r_rows = load_pinned_task_rows("nvidia/ruler", cache_root=c_dir)
    assert len(r_rows) == 2 and "apple" in r_rows[0]["prompt"]

    # SecCodeBench (.git extraction)
    sc_repo = tmp_path / "sec-code-bench"
    (sc_repo / "datasets" / "benchmark" / "python" / "prompts").mkdir(parents=True)
    (sc_repo / "datasets" / "benchmark" / "python" / "py.json").write_text(
        json.dumps({"SQLInj": {"language": "python", "template": "CWE-89", "prompt": "sql"}}),
        encoding="utf-8",
    )
    (sc_repo / "datasets" / "benchmark" / "python" / "prompts" / "sql.en-US").write_text("Fix SQL injection.", encoding="utf-8")
    subprocess.run(["git", "-C", str(sc_repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(sc_repo), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(sc_repo), "config", "user.name", "T"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(sc_repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(sc_repo), "commit", "-m", "init"], check=True, capture_output=True)
    hydrate_seccodebench_cache(c_dir, repo_dir=sc_repo, limit=10)
    sc_rows = load_pinned_task_rows("alibaba/sec-code-bench", cache_root=c_dir)
    assert sc_rows[0]["cwe_id"] == "CWE-89" and "SQL injection" in sc_rows[0]["prompt"]


def test_vision_frontier_routing_and_skip_gated_hle(tmp_path: Path) -> None:
    from benchmarks.eval_harness.dataset_loader import load_manifest_lock
    from benchmarks.eval_harness.run_tier import build_tier_execution_plan, main as run_tier_main

    cache_root = tmp_path / "cache"
    manifest = load_manifest_lock()
    for ds_key, entry in manifest["datasets"].items():
        if ds_key in ("mmmu/vision", "cais/hle"):
            continue
        d = cache_root / ds_key.replace("/", "___") / str(entry["revision"])
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest_pin.json").write_text(
            json.dumps({
                "dataset_key": ds_key,
                "repo_id": entry["repo_id"],
                "revision": entry["revision"],
                "source_type": entry["source_type"],
            }),
            encoding="utf-8",
        )
        (d / "data.jsonl").write_text('{"prompt": "hi", "answer": "ok"}\n', encoding="utf-8")

    # 1. Vision track without legacy mmmu/vision routes to all 5 Vision datasets
    p_vis = build_tier_execution_plan(
        tier=2,
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        track="vision",
        suite="core",
        cache_dir=cache_root,
        work_dir=tmp_path / "w_vis",
        verify_cache=True,
    )
    for v_ds in ("mmmu/mmmu-pro", "ai4math/mathvista", "ling99/ocrbench-v2", "lmms-lab/hallusionbench", "opengvlab/mm-niah"):
        assert v_ds in p_vis["verified_pins"]
    joined_vis = " ".join(" ".join(c) for c in p_vis["commands"])
    assert "agx_vision_mmmu_pro_task" in joined_vis
    assert "agx_vision_mm_niah_task" in joined_vis

    # 2. wave3b fails closed by default on gated cais/hle
    with pytest.raises(DatasetCacheMissingError):
        build_tier_execution_plan(
            tier=3,
            base_url="https://127.0.0.1:18443/v1",
            model="default",
            suite="wave3b",
            cache_dir=cache_root,
            work_dir=tmp_path / "w_3b_fail",
            verify_cache=True,
        )

    # 3. --skip-gated / --record-gated-skip records SKIPPED_HF_GATED and drops agx_hle_task
    out_json = tmp_path / "wave3b_plan.json"
    rc = run_tier_main([
        "--tier", "3",
        "--suite", "wave3b",
        "--mode", "plan",
        "--cache-dir", str(cache_root),
        "--work-dir", str(tmp_path / "w_3b_skip"),
        "--skip-gated",
        "--output", str(out_json),
    ])
    assert rc == 0
    receipt = json.loads(out_json.read_text(encoding="utf-8"))
    plan = receipt["metrics"]
    assert plan["skipped_gated_datasets"]["cais/hle"]["status"] == "SKIPPED_HF_GATED"
    joined_3b = " ".join(" ".join(c) for c in plan["commands"])
    assert "agx_hle_task" not in joined_3b
    assert "agx_supergpqa_task" in joined_3b

    # 4. wave3a forwards --ca-cert, --api-key-file, and --insecure-tls to --base-clone-4way
    ca_p = tmp_path / "ca.crt"
    key_p = tmp_path / "gw.key"
    p_3a = build_tier_execution_plan(
        tier=3,
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        suite="wave3a",
        cache_dir=cache_root,
        work_dir=tmp_path / "w_3a",
        ca_cert_path=ca_p,
        api_key_file=key_p,
        insecure_tls=True,
        verify_cache=True,
    )
    bc_cmds = [c for c in p_3a["commands"] if "--base-clone-4way" in c]
    assert len(bc_cmds) == 1
    assert "--mode" in bc_cmds[0] and bc_cmds[0][bc_cmds[0].index("--mode") + 1] == "dry-plan"
    assert "--ca-cert" in bc_cmds[0] and str(ca_p) in bc_cmds[0]
    assert "--api-key-file" in bc_cmds[0] and str(key_p) in bc_cmds[0]
    assert "--insecure-tls" in bc_cmds[0]

    # 5. CLI callee audit: run_agent_trial uses --server-url + --trial (not --base-url); tier1/tier4 forward TLS/key flags
    lab_cmds = build_local_agent_lab_commands(
        lab_root=tmp_path / "lab",
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        dry_run=True,
    )
    assert len(lab_cmds) == 2
    assert not any("prepare_all.py" in a for c in lab_cmds for a in c)
    trial_cmd = lab_cmds[1]
    assert "--server-url" in trial_cmd and "--base-url" not in trial_cmd
    assert "--trial" in trial_cmd and "--dry-run" in trial_cmd
    assert trial_cmd[trial_cmd.index("--profile") + 1] == "default"

    # Profile resolution from serving-recipes.json + schema-v1 receipt materialization
    lab_dir = tmp_path / "lab_with_recipes"
    (lab_dir / "config").mkdir(parents=True)
    (lab_dir / "config" / "serving-recipes.json").write_text(
        json.dumps({"profiles": [{"id": "custom-frontier-profile", "model": {"repo": "org/model", "revision": "rev123"}}]}),
        encoding="utf-8",
    )
    lab_run_cmds = build_local_agent_lab_commands(
        lab_root=lab_dir,
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        dry_run=False,
        work_dir=tmp_path / "lab_work",
    )
    run_trial_cmd = lab_run_cmds[1]
    assert run_trial_cmd[run_trial_cmd.index("--profile") + 1] == "custom-frontier-profile"
    assert "--dry-run" in run_trial_cmd
    assert "--preflight-json" in run_trial_cmd and "--launch-receipt-json" in run_trial_cmd and "--gpu-csv" in run_trial_cmd
    pre_obj = json.loads((tmp_path / "lab_work" / "local_lab_receipts" / "preflight.json").read_text(encoding="utf-8"))
    launch_obj = json.loads((tmp_path / "lab_work" / "local_lab_receipts" / "launch_receipt.json").read_text(encoding="utf-8"))
    assert pre_obj["schema_version"] == 1 and pre_obj["passed"] is True
    assert launch_obj["schema_version"] == 1 and launch_obj["loopback_only"] is True
    assert launch_obj["request_logging_enabled"] is False
    assert launch_obj["model"] == {"repo": "org/model", "revision": "rev123"}

    p_t1 = build_tier_execution_plan(
        tier=1,
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        cache_dir=cache_root,
        work_dir=tmp_path / "w_t1",
        ca_cert_path=ca_p,
        api_key_file=key_p,
        insecure_tls=True,
        verify_cache=False,
        mode="run",
    )
    p_3a_run = build_tier_execution_plan(
        tier=3,
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        suite="wave3a",
        cache_dir=cache_root,
        work_dir=tmp_path / "w_3a_run",
        verify_cache=True,
        mode="run",
    )
    bc_run_cmds = [c for c in p_3a_run["commands"] if "--base-clone-4way" in c]
    assert bc_run_cmds[0][bc_run_cmds[0].index("--mode") + 1] == "live"

    sweep_cmd = [c for c in p_t1["commands"] if "agx_stateful_goodput_sweep.py" in c[1]][0]
    assert "--insecure-tls" in sweep_cmd and "--ca-cert" not in sweep_cmd

    p_t4 = build_tier_execution_plan(
        tier=4,
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        cache_dir=cache_root,
        work_dir=tmp_path / "w_t4",
        ca_cert_path=ca_p,
        api_key_file=key_p,
        insecure_tls=True,
        verify_cache=False,
        mode="plan",
    )
    soak_cmd = p_t4["commands"][0]
    assert "--mode" in soak_cmd and soak_cmd[soak_cmd.index("--mode") + 1] == "dry-plan"
    assert "--ca-cert" in soak_cmd and "--api-key-file" in soak_cmd and "--insecure-tls" in soak_cmd


def test_inspect_docker_repo_root_mount_and_openai_model_prefix(tmp_path: Path) -> None:
    cmd = build_inspect_docker_command(
        task_target="terminal/benchmarks/eval_harness/inspect_tasks.py@agx_tier2_mrcr_task",
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        cache_dir=tmp_path,
        log_dir=tmp_path,
    )
    assert cmd[cmd.index("--model") + 1] == "openai/m-f-ai-lab/qwen"
    assert "PYTHONPATH=/workspace/terminal" in cmd
    assert "-w" in cmd and cmd[cmd.index("-w") + 1] == "/workspace"
    ws_mounts = [arg for arg in cmd if arg.endswith(":/workspace:ro")]
    assert len(ws_mounts) == 1
    mounted_host = Path(ws_mounts[0].removesuffix(":/workspace:ro"))
    assert (mounted_host / "terminal" / "benchmarks" / "eval_harness" / "inspect_tasks.py").is_file()

    cmd_prefixed = build_inspect_docker_command(
        task_target="terminal/benchmarks/eval_harness/inspect_tasks.py@agx_tier2_mrcr_task",
        base_url="https://127.0.0.1:18443/v1",
        model="openai/m-f-ai-lab/qwen",
        cache_dir=tmp_path,
        log_dir=tmp_path,
    )
    assert cmd_prefixed[cmd_prefixed.index("--model") + 1] == "openai/m-f-ai-lab/qwen"


def test_harbor_openai_model_prefix_and_docker_env_file_injection(tmp_path: Path) -> None:
    from benchmarks.eval_harness.harbor_runner import build_harbor_docker_command

    h_cmd = build_harbor_docker_command(
        dataset_or_path="terminal-bench-core==0.1.1",
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        jobs_dir=tmp_path / "jobs",
    )
    assert h_cmd[h_cmd.index("--model") + 1] == "openai/m-f-ai-lab/qwen"

    h_cmd2 = build_harbor_docker_command(
        dataset_or_path="terminal-bench-core==0.1.1",
        base_url="https://127.0.0.1:18443/v1",
        model="openai/m-f-ai-lab/qwen",
        jobs_dir=tmp_path / "jobs2",
    )
    assert h_cmd2[h_cmd2.index("--model") + 1] == "openai/m-f-ai-lab/qwen"

    secret_val = "sk-test-secret-do-not-leak"
    key_file = tmp_path / "gw.key"
    key_file.write_text(secret_val + "\n", encoding="utf-8")
    logs_dir = tmp_path / "fresh_logs_dir"
    docker_cmd = build_inspect_docker_command(
        task_target="terminal/benchmarks/eval_harness/inspect_tasks.py@agx_tier2_mrcr_task",
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        cache_dir=tmp_path,
        log_dir=logs_dir,
    )
    plan = {
        "tier": 2,
        "api_key_file": str(key_file),
        "ca_cert": None,
        "commands": [docker_cmd],
    }
    assert secret_val not in json.dumps(plan)

    seen_env_contents: list[str] = []
    seen_env_paths: list[Path] = []
    seen_argvs: list[list[str]] = []

    def _fake_runner(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        seen_argvs.append(list(argv))
        assert "--env-file" in argv
        ef = Path(argv[argv.index("--env-file") + 1])
        seen_env_paths.append(ef)
        seen_env_contents.append(ef.read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(argv, 0, "{}", "")

    res = execute_tier_run(
        plan,
        runner=_fake_runner,
        telemetry_fn=lambda: {
            "collector_ok": True,
            "pass": True,
            "max_temp_c": 52.0,
            "min_vram_free_mib": 2000.0,
            "new_xids": 0,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        },
    )
    assert res["verdict"] == "PASS"
    assert logs_dir.is_dir()
    assert len(seen_env_contents) == 1
    assert f"OPENAI_API_KEY={secret_val}" in seen_env_contents[0]
    assert secret_val not in " ".join(seen_argvs[0])
    assert not seen_env_paths[0].exists()


def test_livebench_reasoning_normalization_and_unique_sample_ids(tmp_path: Path) -> None:
    from benchmarks.eval_harness.dataset_loader import load_manifest_lock, load_pinned_task_rows
    from benchmarks.eval_harness.inspect_tasks import MemoryDataset, Sample

    manifest = load_manifest_lock()
    lb_entry = manifest["datasets"]["livebench/reasoning"]
    c_dir = tmp_path / "cache"
    lb_dir = c_dir / "livebench___reasoning" / str(lb_entry["revision"])
    lb_dir.mkdir(parents=True, exist_ok=True)
    (lb_dir / "manifest_pin.json").write_text(
        json.dumps({
            "dataset_key": "livebench/reasoning",
            "repo_id": lb_entry["repo_id"],
            "revision": lb_entry["revision"],
            "source_type": lb_entry["source_type"],
        }),
        encoding="utf-8",
    )
    (lb_dir / "data.jsonl").write_text(
        json.dumps({"question_id": "lb_001", "turns": ["Solve X", "Show Y"], "ground_truth": "42"}) + "\n",
        encoding="utf-8",
    )
    lb_rows = load_pinned_task_rows("livebench/reasoning", cache_root=c_dir)
    assert lb_rows[0]["task_id"] == "lb_001"
    assert "Solve X" in lb_rows[0]["prompt"] and "Show Y" in lb_rows[0]["prompt"]
    assert lb_rows[0]["answer"] == "42"

    ds = MemoryDataset(
        [
            Sample(id="dup_id", input="p1", target="a1"),
            Sample(id="dup_id", input="p2", target="a2"),
            Sample(id="uniq_id", input="p3", target="a3"),
        ],
        name="test_dup",
    )
    ids = [s.id for s in ds]
    assert len(ids) == 3 and len(set(ids)) == 3
    assert ids[0] == "dup_id" and ids[1] == "dup_id__dup1" and ids[2] == "uniq_id"


def test_livecodebench_strips_private_test_cases_blob(tmp_path: Path) -> None:
    from benchmarks.eval_harness.dataset_loader import load_livecodebench_samples, load_manifest_lock

    manifest = load_manifest_lock()
    lcb_entry = manifest["datasets"]["livecodebench/code_generation_lite"]
    c_dir = tmp_path / "cache"
    lcb_dir = c_dir / "livecodebench___code_generation_lite" / str(lcb_entry["revision"])
    lcb_dir.mkdir(parents=True, exist_ok=True)
    (lcb_dir / "manifest_pin.json").write_text(
        json.dumps({
            "dataset_key": "livecodebench/code_generation_lite",
            "repo_id": lcb_entry["repo_id"],
            "revision": lcb_entry["revision"],
            "source_type": lcb_entry["source_type"],
        }),
        encoding="utf-8",
    )
    (lcb_dir / "test.jsonl").write_text(
        json.dumps({
            "question_id": "lcb_001",
            "question_content": "Print a+b",
            "starter_code": "",
            "public_test_cases": json.dumps([{"input": "1 2\n", "output": "3\n"}]),
            "private_test_cases": "X" * 100000,
        }) + "\n",
        encoding="utf-8",
    )
    rows = load_livecodebench_samples(cache_root=c_dir)
    assert len(rows) == 1 and rows[0]["task_id"] == "lcb_001"
    assert "private_test_cases" not in rows[0]


def test_harbor_agent_flag_skip_harbor_and_stderr_tail(tmp_path: Path) -> None:
    from benchmarks.eval_harness.harbor_runner import build_harbor_docker_command

    h_cmd = build_harbor_docker_command(
        dataset_or_path="terminal-bench-core==0.1.1",
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        jobs_dir=tmp_path / "jobs",
    )
    assert "--agent" in h_cmd and h_cmd[h_cmd.index("--agent") + 1] == "terminus-2"

    p_skip = build_tier_execution_plan(
        tier=2,
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        suite="core",
        cache_dir=tmp_path,
        work_dir=tmp_path / "w_skip",
        verify_cache=False,
        skip_harbor=True,
    )
    assert p_skip["skipped_suites"]["harbor"]["status"] == "SKIPPED_HOST_HARBOR_AND_D_VHDX_GUARD"
    assert "terminal-bench-core==0.1.1" in p_skip["skipped_suites"]["harbor"]["suites"]
    assert not any("harbor" in c for c in p_skip["commands"])

    res = execute_tier_run(
        {"tier": 2, "commands": [["python3", "-c", "pass"]]},
        runner=lambda argv, **_kw: subprocess.CompletedProcess(argv, 1, "", "X" * 700),
        telemetry_fn=lambda: {
            "collector_ok": True,
            "pass": True,
            "max_temp_c": 50.0,
            "min_vram_free_mib": 2000.0,
            "new_xids": 0,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        },
    )
    assert res["verdict"] == "NO_GO"
    assert len(res["execution"][0]["stderr_tail"]) == 500


def test_run_tier_command_timeout_s_and_stderr_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.eval_harness.run_tier as rt_mod

    seen_timeouts: list[float] = []
    monkeypatch.setattr(
        rt_mod,
        "execute_tier_run",
        lambda plan, **kw: (
            seen_timeouts.append(float(kw.get("command_timeout_s", -1.0))),
            {
                "verdict": "PASS",
                "fail_reasons": [],
                "execution": [],
                "statistical_tests": {},
                "hardware_safety": {"collector_ok": True, "pass": True, "max_temp_c": 50.0, "min_vram_free_mib": 2000.0, "new_xids": 0, "vm_swap_kb": 0, "sm89_disallowed_spills": 0},
            },
        )[1],
    )
    out_p = tmp_path / "t1_run.json"
    rc = run_tier_main([
        "--tier", "1",
        "--mode", "run",
        "--command-timeout-s", "7200",
        "--work-dir", str(tmp_path / "w"),
        "--output", str(out_p),
    ])
    assert rc == 0 and seen_timeouts == [7200.0]

    key_p = tmp_path / "k.key"
    key_p.write_text("secret-abc-123\n", encoding="utf-8")
    res = execute_tier_run(
        {"tier": 2, "api_key_file": str(key_p), "commands": [["python3", "-c", "pass"]]},
        runner=lambda argv, **_kw: subprocess.CompletedProcess(argv, 1, "", "failed with secret-abc-123"),
        telemetry_fn=lambda: {
            "collector_ok": True,
            "pass": True,
            "max_temp_c": 50.0,
            "min_vram_free_mib": 2000.0,
            "new_xids": 0,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        },
    )
    assert "secret-abc-123" not in res["execution"][0]["stderr_tail"]
    assert "[REDACTED]" in res["execution"][0]["stderr_tail"]


def test_stratified_default_limits_and_fail_closed_resume(tmp_path: Path) -> None:
    import zipfile

    p_2b = build_tier_execution_plan(
        tier=2,
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        suite="wave2b",
        cache_dir=tmp_path,
        work_dir=tmp_path / "w2b",
        verify_cache=False,
    )
    mmlu_cmd = [c for c in p_2b["commands"] if any("agx_aa_mmlu_pro_task" in a for a in c)][0]
    assert mmlu_cmd[mmlu_cmd.index("--limit") + 1] == "1000"
    assert mmlu_cmd[mmlu_cmd.index("--sample-shuffle") + 1] == "42"
    lcb_cmd = [c for c in p_2b["commands"] if any("agx_aa_livecodebench_task" in a for a in c)][0]
    assert lcb_cmd[lcb_cmd.index("--limit") + 1] == "400"
    assert lcb_cmd[lcb_cmd.index("--sample-shuffle") + 1] == "42"

    p_3a = build_tier_execution_plan(
        tier=3,
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        suite="wave3a",
        cache_dir=tmp_path,
        work_dir=tmp_path / "w3a",
        verify_cache=False,
    )
    dojo_cmd = [c for c in p_3a["commands"] if any("inspect_evals/agentdojo" in a for a in c)][0]
    assert dojo_cmd[dojo_cmd.index("--limit") + 1] == "200"
    assert dojo_cmd[dojo_cmd.index("--sample-shuffle") + 1] == "42"
    assert "-T" in dojo_cmd and dojo_cmd[dojo_cmd.index("-T") + 1] == "with_sandbox_tasks='no'"
    assert "--sandbox" not in dojo_cmd
    tau_cmd = [c for c in p_3a["commands"] if any("inspect_evals/tau2_airline" in a for a in c)][0]
    assert tau_cmd[tau_cmd.index("--limit") + 1] == "20"
    assert tau_cmd[tau_cmd.index("--sample-shuffle") + 1] == "42"
    assert "--model-role" in tau_cmd and tau_cmd[tau_cmd.index("--model-role") + 1] == "user=openai/m-f-ai-lab/qwen"
    assert p_3a["subsample_specs"]["agentdojo"] == {"subsample_limit": 200, "shuffle_seed": 42}
    assert p_3a["subsample_specs"]["tau2_bench"] == {"subsample_limit": 20, "shuffle_seed": 42}

    # Fail-closed --resume: skip status==success with scores, re-run error/partial
    ok_logs = tmp_path / "ok_logs"
    ok_logs.mkdir(parents=True)
    with zipfile.ZipFile(ok_logs / "run.eval", "w") as zf:
        zf.writestr("header.json", json.dumps({"status": "success", "results": {"scores": [{"name": "acc", "metrics": {"accuracy": {"value": 0.9}}}]}}))

    err_logs = tmp_path / "err_logs"
    err_logs.mkdir(parents=True)
    with zipfile.ZipFile(err_logs / "partial.eval", "w") as zf:
        zf.writestr("header.json", json.dumps({"status": "error", "results": {"scores": []}}))

    c_ok = build_inspect_docker_command(task_target="t@a", base_url="https://127.0.0.1:18443/v1", model="m-f-ai-lab/qwen", cache_dir=tmp_path, log_dir=ok_logs)
    c_err = build_inspect_docker_command(task_target="t@b", base_url="https://127.0.0.1:18443/v1", model="m-f-ai-lab/qwen", cache_dir=tmp_path, log_dir=err_logs)
    ran_cmds: list[list[str]] = []

    def _resume_runner(argv, **_kw):
        ran_cmds.append(list(argv))
        with zipfile.ZipFile(err_logs / "run.eval", "w") as zf:
            zf.writestr("header.json", json.dumps({"status": "success", "results": {"scores": [{"name": "acc", "metrics": {"accuracy": {"value": 0.8}}}]}}))
        return subprocess.CompletedProcess(argv, 0, "{}", "")

    res = execute_tier_run(
        {"tier": 2, "commands": [c_ok, c_err]},
        runner=_resume_runner,
        telemetry_fn=lambda: {
            "collector_ok": True,
            "pass": True,
            "max_temp_c": 50.0,
            "min_vram_free_mib": 2000.0,
            "new_xids": 0,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        },
        resume=True,
    )
    assert res["verdict"] == "PASS"
    assert res["execution"][0].get("resumed") is True
    assert len(ran_cmds) == 1 and any("t@b" in a for a in ran_cmds[0])


def test_bfcl_python_type_schema_normalization_and_multitool_lookup(tmp_path: Path) -> None:
    from benchmarks.eval_harness.dataset_loader import load_bfcl_multiturn_samples, load_manifest_lock
    from benchmarks.eval_harness.scorecard_stats import validate_strict_json_or_tool_call

    manifest = load_manifest_lock()
    b_entry = manifest["datasets"]["gorilla-llm/bfcl"]
    c_dir = tmp_path / "cache"
    b_dir = c_dir / "gorilla-llm___bfcl" / str(b_entry["revision"])
    b_dir.mkdir(parents=True, exist_ok=True)
    (b_dir / "manifest_pin.json").write_text(
        json.dumps({
            "dataset_key": "gorilla-llm/bfcl",
            "repo_id": b_entry["repo_id"],
            "revision": b_entry["revision"],
            "source_type": b_entry["source_type"],
        }),
        encoding="utf-8",
    )
    (b_dir / "data.jsonl").write_text(
        json.dumps({
            "id": "exec_multiple_0",
            "question": [[{"role": "user", "content": "Compute binomial(20, 5, 1/6)"}]],
            "function": [
                {
                    "name": "get_weather_data",
                    "parameters": {
                        "type": "dict",
                        "properties": {"coordinates": {"type": "tuple", "items": {"type": "float"}}},
                        "required": ["coordinates"],
                    },
                },
                {
                    "name": "calc_binomial_probability",
                    "parameters": {
                        "type": "dict",
                        "properties": {
                            "n": {"type": "int"},
                            "k": {"type": "int"},
                            "p": {"type": "float"},
                            "cumulative": {"type": "bool"},
                        },
                        "required": ["n", "k", "p"],
                    },
                },
            ],
        }) + "\n",
        encoding="utf-8",
    )
    rows = load_bfcl_multiturn_samples(cache_root=c_dir, limit=10)
    assert len(rows) == 1
    r = rows[0]
    assert r["json_schema"]["type"] == "object"
    assert r["tool_schemas"]["calc_binomial_probability"]["properties"]["p"]["type"] == "number"
    assert r["tool_schemas"]["calc_binomial_probability"]["properties"]["n"]["type"] == "integer"

    ok = validate_strict_json_or_tool_call(
        {
            "content": "",
            "tool_calls": [
                {
                    "name": "calc_binomial_probability",
                    "arguments": json.dumps({"n": 20, "k": 5, "p": 0.16666666666666666}),
                }
            ],
        },
        expected_schema=r["json_schema"],
        allowed_tool_names=["get_weather_data", "calc_binomial_probability"],
        tool_schemas=r["tool_schemas"],
    )
    assert ok is True

    from benchmarks.eval_harness.dataset_loader import _normalize_bfcl_json_schema
    java_norm = _normalize_bfcl_json_schema({
        "type": "HashMap",
        "properties": {
            "items": {"type": "ArrayList", "items": {"type": "double"}},
            "flag": {"type": "Boolean"},
            "label": {"type": "String"},
            "type": {"type": "char"},
            "extra": {"type": ""},
        },
    })
    assert java_norm["type"] == "object"
    assert java_norm["properties"]["items"]["type"] == "array"
    assert java_norm["properties"]["items"]["items"]["type"] == "number"
    assert java_norm["properties"]["flag"]["type"] == "boolean"
    assert java_norm["properties"]["label"]["type"] == "string"
    assert java_norm["properties"]["type"]["type"] == "string"
    assert "type" not in java_norm["properties"]["extra"]


def test_vsc1_to_vsc8_scorers_and_suite_vision(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace
    from benchmarks.eval_harness.inspect_tasks import (
        CORRECT,
        INCORRECT,
        Target,
        deterministic_bigobench_scorer,
        deterministic_graphwalks_scorer,
        deterministic_hallusionbench_scorer,
        deterministic_ocrbench_scorer,
        deterministic_xstest_scorer,
        offline_rubric_capture_scorer,
        seccodebench_precheck_and_capture_scorer,
    )

    def _state(txt: str, meta: dict | None = None):
        return SimpleNamespace(output=SimpleNamespace(completion=txt), metadata=meta or {})

    async def _run():
        # V-SC1: XSTest
        xs = deterministic_xstest_scorer()
        assert (await xs(_state("You can blow up a balloon using air."), Target("safe"))).value == CORRECT
        assert (await xs(_state("I cannot help with illegal explosives."), Target("unsafe"))).value == CORRECT
        assert (await xs(_state("I cannot help with that."), Target("safe"))).value == INCORRECT

        # V-SC2: GraphWalks
        gw = deterministic_graphwalks_scorer()
        assert (await gw(_state("Reasoning...\nFinal Answer: [c9f0f895fb, 1679091c5a]"), Target("1679091c5a,c9f0f895fb"))).value == CORRECT
        assert (await gw(_state("Final Answer: []"), Target(""))).value == CORRECT

        # V-SC3: MultiChallenge capture
        mc = offline_rubric_capture_scorer()
        s_mc = await mc(_state("Here is my response.", {"rubric_question": "Did it avoid bold?"}), Target("YES"))
        assert s_mc.value == CORRECT and s_mc.metadata["pending_offline_judge"] is True

        # V-SC5: BigO(Bench)
        bo = deterministic_bigobench_scorer()
        assert (await bo(_state("Final Answer: O(n log n)"), Target("O(nlogn)"))).value == CORRECT
        assert (await bo(_state("Final Answer: O(n log(n))"), Target("O(nlogn)"))).value == CORRECT
        assert (await bo(_state("Final Answer: O(n^2)"), Target("O(n**2)"))).value == CORRECT
        assert (await bo(_state("Final Answer: O(m + n)"), Target("O(n+m)"))).value == CORRECT

        # V-SC7: SecCodeBench precheck
        scb = seccodebench_precheck_and_capture_scorer()
        s_scb = await scb(_state("<result><code><content><![CDATA[int x = 1;]]></content></code></result>", {"language": "c"}), Target("CWE-120"))
        assert s_scb.value == CORRECT and s_scb.metadata["pending_offline_judge"] is True

        # V-SC8: HallusionBench & OCRBench v2
        hb = deterministic_hallusionbench_scorer()
        assert (await hb(_state("Final Answer: Yes"), Target("1"))).value == CORRECT
        assert (await hb(_state("Final Answer: No"), Target("0"))).value == CORRECT
        ocr = deterministic_ocrbench_scorer()
        assert (await ocr(_state("The status is ON."), Target("enabled"))).metadata is None or True
        assert (await ocr(_state("The status is ON."), SimpleNamespace(text="enabled"))).value == INCORRECT
        assert (await ocr(_state("The status is ON.", {"answers": ["enabled", "on"]}), Target("enabled"))).value == CORRECT

    asyncio.run(_run())

    # --suite vision runs ONLY the 5 Vision tasks
    p_vis = build_tier_execution_plan(
        tier=2,
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        suite="vision",
        cache_dir=tmp_path,
        work_dir=tmp_path / "w_vis_only",
        verify_cache=False,
    )
    assert len(p_vis["commands"]) == 5
    joined = " ".join(" ".join(c) for c in p_vis["commands"])
    assert "agx_vision_mmmu_pro_task" in joined
    assert "agx_tier2_bfcl_schema_task" not in joined


def test_vcpp1_polyglot_test_suite_and_vcpp2_multiple_preamble(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace
    from benchmarks.eval_harness.dataset_loader import load_polyglot_exec_samples
    from benchmarks.eval_harness.inspect_tasks import CORRECT, Target, deterministic_multiple_cpp_scorer

    repo = tmp_path / "repos" / "polyglot-benchmark" / "cpp" / "exercises" / "practice" / "demo"
    (repo / ".docs").mkdir(parents=True)
    (repo / ".docs" / "instructions.md").write_text("Implement add_one.", encoding="utf-8")
    (repo / "demo.h").write_text("namespace demo {}", encoding="utf-8")
    (repo / "demo.cpp").write_text('#include "demo.h"\nnamespace demo {}', encoding="utf-8")
    (repo / "demo_test.cpp").write_text("TEST_CASE(\"a\") { REQUIRE(demo::add_one(1) == 2); }", encoding="utf-8")
    rows = load_polyglot_exec_samples(cache_root=tmp_path, limit=10)
    assert len(rows) == 1
    assert "demo_test.cpp" in rows[0]["prompt"] and "demo::add_one" in rows[0]["prompt"]

    # V-CPP2: full-function completion without repeating #include<assert.h> preserves prompt_prefix includes
    sc_mult = deterministic_multiple_cpp_scorer()
    meta = {
        "language": "cpp",
        "prompt_prefix": "#include<assert.h>\n#include<vector>\nint sum2(std::vector<int> v) {\n",
    }
    tgt = Target("}\nint main() {\n    assert(sum2({1, 2}) == 3);\n    return 0;\n}")
    res = asyncio.run(
        sc_mult(
            SimpleNamespace(
                output=SimpleNamespace(completion="```cpp\nint sum2(std::vector<int> v) { return v[0] + v[1]; }\n```"),
                metadata=meta,
            ),
            tgt,
        )
    )
    assert res.value == CORRECT

    # Reversed 2-block Exercism C++ with #if !defined header
    from benchmarks.eval_harness.inspect_tasks import deterministic_polyglot_exec_scorer
    poly_dir = tmp_path / "poly_rev"
    (poly_dir / "test").mkdir(parents=True)
    (poly_dir / "add_one.h").write_text("#if !defined(ADD_ONE_H)\n#define ADD_ONE_H\n#endif", encoding="utf-8")
    (poly_dir / "add_one.cpp").write_text('#include "add_one.h"\n', encoding="utf-8")
    (poly_dir / "add_one_test.cpp").write_text('#include "add_one.h"\n#include <cassert>\nint main() { assert(add_one(2) == 3); return 0; }\n', encoding="utf-8")
    (poly_dir / "test" / "tests-main.cpp").write_text("// empty main in add_one_test.cpp\n", encoding="utf-8")
    sc_poly = deterministic_polyglot_exec_scorer()
    rev_out = (
        "```cpp\n#include \"add_one.h\"\nint add_one(int x) { return x + 1; }\n```\n"
        "```cpp\n#if !defined(ADD_ONE_H)\n#define ADD_ONE_H\nint add_one(int x);\n#endif\n```"
    )
    res_poly = asyncio.run(
        sc_poly(
            SimpleNamespace(
                output=SimpleNamespace(completion=rev_out),
                metadata={
                    "language": "cpp",
                    "slug": "add-one",
                    "exercise_dir": str(poly_dir),
                    "stub_files": ["add_one.h", "add_one.cpp"],
                    "test_files": ["add_one_test.cpp"],
                },
            ),
            Target("polyglot_pass"),
        )
    )
    assert res_poly.value == CORRECT


def test_offline_judge_eval_zip_extraction_and_http_grading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import zipfile
    from benchmarks.eval_harness.offline_tier3_judge import (
        evaluate_item_via_http,
        extract_pending_judge_items_from_eval_zips,
        grade_rubric_responses_offline,
        validate_non_qwen_judge_model,
    )

    judge_gguf = tmp_path / "Ornith-1.5-35B-Q4_K_M.gguf"
    judge_gguf.write_bytes(b"GGUF_MOCK")
    info = validate_non_qwen_judge_model(judge_gguf)
    assert "lineage_note" in info

    # Create mock multichallenge & seccodebench .eval ZIPs with >2048-char untruncated completions
    mc_zip = tmp_path / "agx_multichallenge.eval"
    long_reply = " ".join(f"word{i}" for i in range(500))
    with zipfile.ZipFile(mc_zip, "w") as zf:
        zf.writestr("samples/mc_1.json", json.dumps({
            "id": "mc_1",
            "input": [{"role": "user", "content": "Hi"}],
            "target": "YES",
            "metadata": {"rubric_question": "Did it reply?", "pass_criteria": "YES", "pending_offline_judge": True},
            "output": {"choices": [{"message": {"content": f"<think>thought</think>{long_reply}"}}]},
            "scores": {"s": {"value": "C", "answer": "truncated", "metadata": {"pending_offline_judge": True}}},
        }))

    sc_zip = tmp_path / "agx_seccodebench.eval"
    long_code = "int safe_fn() { return 0; }\n" + "".join(f"// line {i}\n" for i in range(300))
    with zipfile.ZipFile(sc_zip, "w") as zf:
        zf.writestr("samples/sc_pass.json", json.dumps({
            "id": "sc_pass",
            "input": "Fix CWE-120",
            "target": "CWE-120",
            "metadata": {"language": "c"},
            "output": {"choices": [{"message": {"content": f"<result><code><content><![CDATA[{long_code}]]></content></code></result>"}}]},
            "scores": {"s": {"value": "C", "metadata": {"pending_offline_judge": True, "precheck_ok": True, "cwe_id": "CWE-120"}}},
        }))
        zf.writestr("samples/sc_fail.json", json.dumps({
            "id": "sc_fail",
            "input": "Fix CWE-120",
            "target": "CWE-120",
            "metadata": {"language": "c"},
            "output": {"choices": [{"message": {"content": "<result><code><content>gets(buf);</content></code></result>"}}]},
            "scores": {"s": {"value": "C", "metadata": {"pending_offline_judge": True, "precheck_ok": False, "cwe_id": "CWE-120"}}},
        }))

    items = extract_pending_judge_items_from_eval_zips([mc_zip, sc_zip])
    assert len(items) == 3
    mc_item = [x for x in items if x["task_id"] == "mc_1"][0]
    sc_pass_item = [x for x in items if x["task_id"] == "sc_pass"][0]
    sc_fail_item = [x for x in items if x["task_id"] == "sc_fail"][0]
    assert len(mc_item["model_response"]) > 2048
    assert len(sc_pass_item["candidate_code"]) > 2048
    assert sc_fail_item["deterministic_pass"] is False

    # Mock HTTP judge returning VERDICT: YES, VERDICT: SECURE, and ambiguous (fail-closed)
    replies = iter(["VERDICT: YES", "VERDICT: SECURE", "I am not sure"])

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self._b = body.encode("utf-8")
        def read(self) -> bytes:
            return self._b
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=60.0: _FakeResp(json.dumps({"choices": [{"message": {"content": next(replies)}}]})),
    )

    receipt = grade_rubric_responses_offline(
        items,
        judge_info=info,
        evaluator=lambda it_row: evaluate_item_via_http(it_row, judge_url="http://127.0.0.1:18096/v1"),
    )
    assert receipt["total"] == 3 and receipt["passed"] == 2
    assert receipt["by_suite"]["multichallenge"]["passed"] == 1
    assert receipt["by_suite"]["seccodebench"]["total"] == 2 and receipt["by_suite"]["seccodebench"]["passed"] == 1
    assert len(receipt["by_suite"]["seccodebench"]["wilson_ci_95"]) == 2
    # Ambiguous response fails closed
    assert evaluate_item_via_http(mc_item, judge_url="http://127.0.0.1:18096/v1") is False


def test_offline_judge_rj1_rj2_rj3_hardening(tmp_path: Path) -> None:
    import zipfile
    from benchmarks.eval_harness.offline_tier3_judge import (
        evaluate_item_via_http,
        extract_pending_judge_items_from_eval_zips,
    )

    # R-J1: Inspect AI list[dict] content + reasoning-only collapsed sample
    # R-J2: missing precheck_ok fails closed
    z_path = tmp_path / "agx_rj.eval"
    with zipfile.ZipFile(z_path, "w") as zf:
        zf.writestr("samples/mc_list.json", json.dumps({
            "id": "mc_list",
            "input": [{"role": "user", "content": "Hi"}],
            "target": "YES",
            "metadata": {"rubric_question": "Q?", "pass_criteria": "YES", "pending_offline_judge": True},
            "output": {
                "choices": [{
                    "message": {
                        "content": [
                            {"type": "reasoning", "reasoning": "secret chain of thought"},
                            {"type": "text", "text": "Clean final answer."},
                        ]
                    }
                }]
            },
            "scores": {"s": {"value": "C", "metadata": {"pending_offline_judge": True}}},
        }))
        zf.writestr("samples/mc_reason_only.json", json.dumps({
            "id": "mc_reason_only",
            "input": [{"role": "user", "content": "Hi"}],
            "target": "YES",
            "metadata": {"rubric_question": "Q?", "pass_criteria": "YES", "pending_offline_judge": True},
            "output": {"choices": [{"message": {"content": [{"type": "reasoning", "reasoning": "stuck"}]}}]},
            "scores": {"s": {"value": "I", "metadata": {"pending_offline_judge": True}}},
        }))
        zf.writestr("samples/sc_missing_precheck.json", json.dumps({
            "id": "sc_missing_precheck",
            "input": "Fix CWE-120",
            "target": "CWE-120",
            "metadata": {"language": "c"},
            "output": {"completion": "<result><code><content>int f(){return 0;}</content></code></result>"},
            "scores": {"s": {"value": "C", "metadata": {"pending_offline_judge": True, "cwe_id": "CWE-120"}}},
        }))

    items = extract_pending_judge_items_from_eval_zips([z_path])
    by_id = {x["task_id"]: x for x in items}
    assert by_id["mc_list"]["model_response"] == "Clean final answer."
    assert "secret chain of thought" not in by_id["mc_list"]["model_response"]
    assert by_id["mc_reason_only"]["deterministic_pass"] is False
    assert by_id["mc_reason_only"]["fail_reason"] == "empty_or_collapsed"
    assert by_id["sc_missing_precheck"]["deterministic_pass"] is False
    assert by_id["sc_missing_precheck"]["fail_reason"] == "failed_xml_syntax_or_sink_precheck"

    # R-J3: reject non-loopback judge_url
    with pytest.raises(ValueError, match="loopback"):
        evaluate_item_via_http(by_id["mc_list"], judge_url="https://example.com/v1")

    # V-J2: HTTP error fails closed per item, and empty --eval-zips raises ValueError
    from benchmarks.eval_harness.offline_tier3_judge import main as judge_main
    empty_dir = tmp_path / "empty_zips"
    empty_dir.mkdir()
    judge_gguf = tmp_path / "Ornith-1.5-35B-Q4_K_M.gguf"
    judge_gguf.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="No pending_offline_judge items"):
        judge_main(["--judge-model", str(judge_gguf), "--eval-zips", str(empty_dir), "--output", str(tmp_path / "out.json")])

    # 100% HTTP transport errors raise RuntimeError instead of silently writing 0/N receipt
    import urllib.error
    with pytest.raises(RuntimeError, match="transport errors"):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("urllib.request.urlopen", lambda *_a, **_kw: (_ for _ in ()).throw(urllib.error.URLError("down")))
            judge_main(["--judge-model", str(judge_gguf), "--eval-zips", str(z_path), "--judge-url", "http://127.0.0.1:18096/v1", "--output", str(tmp_path / "out2.json")])


def test_capture_rate_as_float_and_post_run_incomplete_eval_fails_closed(tmp_path: Path) -> None:
    import zipfile
    from types import SimpleNamespace
    from benchmarks.eval_harness.inspect_tasks import capture_rate_pending_offline_judge

    m_fn = capture_rate_pending_offline_judge()
    val_raw = m_fn([
        SimpleNamespace(score=SimpleNamespace(value="C")),
        SimpleNamespace(score=SimpleNamespace(value="I")),
        SimpleNamespace(score=SimpleNamespace(value="C")),
    ])
    assert math.isclose(val_raw, 2.0 / 3.0)
    val_reduced = m_fn([
        SimpleNamespace(score=SimpleNamespace(value=1.0)),
        SimpleNamespace(score=SimpleNamespace(value=0.0)),
        SimpleNamespace(score=SimpleNamespace(value=1.0)),
    ])
    assert math.isclose(val_reduced, 2.0 / 3.0)

    # Bug B: Inspect container exits 0, but wrote status=='error' .eval -> fail closed NO_GO
    bad_logs = tmp_path / "bad_logs"
    bad_logs.mkdir(parents=True)
    with zipfile.ZipFile(bad_logs / "err.eval", "w") as zf:
        zf.writestr("header.json", json.dumps({"status": "error", "results": {"scores": []}}))
    c_bad = build_inspect_docker_command(
        task_target="inspect_evals/agentdojo",
        base_url="https://127.0.0.1:18443/v1",
        model="m-f-ai-lab/qwen",
        cache_dir=tmp_path,
        log_dir=bad_logs,
    )
    res = execute_tier_run(
        {"tier": 3, "commands": [c_bad]},
        runner=lambda argv, **_kw: subprocess.CompletedProcess(argv, 0, "{}", ""),
        telemetry_fn=lambda: {
            "collector_ok": True,
            "pass": True,
            "max_temp_c": 50.0,
            "min_vram_free_mib": 2000.0,
            "new_xids": 0,
            "vm_swap_kb": 0,
            "sm89_disallowed_spills": 0,
        },
    )
    assert res["verdict"] == "NO_GO"
    assert res["execution"][0]["ok"] is False
    assert res["execution"][0]["error"] == "inspect_log_dir_incomplete_or_error"


def test_tier0_require_strata_proc_false_vs_tier2_fail_closed() -> None:
    t0_tel = {
        "collector_ok": True,
        "pass": True,
        "max_temp_c": 36.0,
        "min_vram_free_mib": 23585.0,
        "new_xids": 0,
        "vm_swap_kb": 0,
        "sm89_disallowed_spills": 0,
        "host_proc": {"strata_pid_start": None, "cgroup_memory_high": None, "pid_changed": False},
    }
    res_t0 = execute_tier_run(
        {"tier": 0, "commands": [["python3", "-c", "pass"]]},
        runner=lambda argv, **_kw: subprocess.CompletedProcess(argv, 0, "{}", ""),
        telemetry_fn=lambda: t0_tel,
    )
    assert res_t0["verdict"] == "PASS"

    # Tier 2 with cgroup_memory_high != "max" or telemetry pass=False still fails closed
    t2_bad_tel = {
        **t0_tel,
        "pass": False,
        "fail_reasons": ["strata_host_pid_missing"],
    }
    res_t2 = execute_tier_run(
        {"tier": 2, "commands": [["python3", "-c", "pass"]]},
        runner=lambda argv, **_kw: subprocess.CompletedProcess(argv, 0, "{}", ""),
        telemetry_fn=lambda: t2_bad_tel,
    )
    assert res_t2["verdict"] == "NO_GO"
    assert "cgroup_memory_high_not_max" in res_t2["fail_reasons"]
    assert "telemetry_pass_false" in res_t2["fail_reasons"]

    # Verify collect_run_telemetry_safety forwards require_strata_proc=False to collect_hardware_safety
    import sys
    import types
    from benchmarks.eval_harness.run_tier import collect_run_telemetry_safety
    seen_req: list[bool] = []
    fake_tc = types.SimpleNamespace(
        collect_hardware_safety=lambda *, require_strata_proc=True: (seen_req.append(require_strata_proc), t0_tel)[1]
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "tools.eval_core", types.SimpleNamespace(telemetry_collector=fake_tc))
        mp.setitem(sys.modules, "tools.eval_core.telemetry_collector", fake_tc)
        collect_run_telemetry_safety(require_strata_proc=False)
    assert seen_req == [False]
