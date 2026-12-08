from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.eval_harness.dataset_loader import (
    MANIFEST_LOCK_PATH,
    _dataset_cache_subdir,
    _read_cached_rows,
    hydrate_mm_niah_images,
    load_deep_context_samples,
    load_manifest_lock,
)
from benchmarks.eval_harness.harbor_runner import (
    HARBOR_SUITE_SPECS,
    build_harbor_host_command,
    enforce_harbor_disk_guard,
    parse_harbor_job_results,
    run_harbor_host_suite,
)
from benchmarks.eval_harness.inspect_tasks import (
    TRACK4_SUITE_SPECS,
    agx_cruxeval_task,
    agx_vision_mathvista_task,
    agx_vision_mm_niah_task,
    deterministic_cruxeval_scorer,
    deterministic_mathvista_scorer,
)
from benchmarks.serving_eval.agx_stateful_goodput_sweep import WORKLOAD_PROFILES
from benchmarks.serving_eval.aiperf_w1_w4_runner import write_aiperf_jsonl_dataset

_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _write_pin(ds_dir: Path, ds_key: str) -> None:
    manifest = load_manifest_lock(MANIFEST_LOCK_PATH)
    entry = manifest["datasets"][ds_key]
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "manifest_pin.json").write_text(
        json.dumps(
            {
                "dataset": ds_key,
                "repo_id": entry["repo_id"],
                "revision": entry["revision"],
                "source_type": entry["source_type"],
                "split": entry["split"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _cache_subdir(root: Path, ds_key: str) -> Path:
    manifest = load_manifest_lock(MANIFEST_LOCK_PATH)
    rev = manifest["datasets"][ds_key]["revision"]
    return _dataset_cache_subdir(root, ds_key, rev)


def test_babilong_max_tokens_bumped_to_2048() -> None:
    assert TRACK4_SUITE_SPECS["babilong"]["max_tokens"] == 2048


def test_mm_niah_hydrates_images_and_attaches_vision_payload(tmp_path: Path) -> None:
    ds_dir = _cache_subdir(tmp_path, "opengvlab/mm-niah")
    _write_pin(ds_dir, "opengvlab/mm-niah")
    rows = [
        {
            "id": "mm_0",
            "images_list": ["obelics/img0.png"],
            "context": "Context with image.",
            "question": "What color is the pixel?",
            "answer": "blue",
        },
        {
            "id": "mm_1",
            "images_list": ["obelics/img1.png"],
            "context": "Second context.",
            "question": "Count objects.",
            "answer": "1",
        },
    ]
    (ds_dir / "retrieval-image.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    tar_path = tmp_path / "images.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in ("obelics/img0.png", "obelics/img1.png"):
            info = tarfile.TarInfo(name=rel)
            info.size = len(_TINY_PNG)
            tf.addfile(info, io.BytesIO(_TINY_PNG))

    extracted = hydrate_mm_niah_images(ds_dir, tar_path=tar_path)
    assert len(extracted) == 2

    loaded = load_deep_context_samples("opengvlab/mm-niah", cache_root=tmp_path, limit=2)
    assert len(loaded) == 2
    assert all(len(r["image_paths"]) == 1 for r in loaded)

    task = agx_vision_mm_niah_task(cache_dir=str(tmp_path), limit=2)
    assert len(task.dataset) == 2
    for sample in task.dataset:
        msg = sample.input[0]
        content = msg.content if hasattr(msg, "content") else msg["content"]
        has_img = any(
            (getattr(c, "type", None) == "image" or (isinstance(c, dict) and c.get("type") == "image_url"))
            for c in content
        )
        assert has_img, "Expected real image payload attached to mm_niah sample"


def test_cruxeval_i_sandbox_execution_grading(tmp_path: Path) -> None:
    ds_dir = _cache_subdir(tmp_path, "cruxeval-org/cruxeval")
    _write_pin(ds_dir, "cruxeval-org/cruxeval")
    (ds_dir / "data.jsonl").write_text(
        json.dumps(
            {
                "id": "crux_i_1",
                "mode": "input",
                "code": "def f(nums):\n    return len(nums)",
                "input": "[1, 2, 3]",
                "output": "3",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    task = agx_cruxeval_task(cache_dir=str(tmp_path), limit=1)
    assert task.metadata["sandbox_network_none"] is True
    sample = list(task.dataset)[0]
    assert sample.metadata["code"].startswith("def f")

    # Alternative valid input [10, 20, 30] != "[1, 2, 3]" still returns 3 -> CORRECT via sandbox execution
    scorer_sub = deterministic_cruxeval_scorer(use_docker=False)
    state_ok = SimpleNamespace(
        output=SimpleNamespace(completion="Final Answer: [10, 20, 30]"),
        metadata=sample.metadata,
    )
    res_ok = asyncio.run(scorer_sub(state_ok, SimpleNamespace(text=sample.target)))
    assert res_ok.value == 1.0 or res_ok.value == "C"

    state_bad = SimpleNamespace(
        output=SimpleNamespace(completion="Final Answer: [10]"),
        metadata=sample.metadata,
    )
    res_bad = asyncio.run(scorer_sub(state_bad, SimpleNamespace(text=sample.target)))
    assert res_bad.value == 0.0 or res_bad.value == "I"

    # Quoted string, dict, and multi-arg inputs must not SyntaxError
    for cid, code, pred, exp_out in (
        ("str_1", "def f(s):\n    return s.upper()", "'hello'", "'HELLO'"),
        ("dict_1", "def f(d):\n    return d['a']", "{'a': 7}", "7"),
        ("multi_1", "def f(s, n):\n    return s * n", "'ab', 2", "'abab'"),
    ):
        st = SimpleNamespace(
            output=SimpleNamespace(completion=f"Final Answer: {pred}"),
            metadata={"mode": "input", "code": code, "output": exp_out},
        )
        r_case = asyncio.run(scorer_sub(st, SimpleNamespace(text="__different__")))
        assert r_case.value == 1.0 or r_case.value == "C", f"Failed CruxEval-I case {cid}"

    # Fail-closed when use_docker=None and docker fails (never silently falls back to host subprocess)
    def _failing_docker(argv, **_kwargs):
        return subprocess.CompletedProcess(argv, 125, "", "docker: daemon not running")

    scorer_fail_closed = deterministic_cruxeval_scorer(use_docker=None, docker_runner=_failing_docker)
    res_fc = asyncio.run(scorer_fail_closed(state_ok, SimpleNamespace(text=sample.target)))
    assert res_fc.value == 0.0 or res_fc.value == "I"

    # Docker --network none command construction path
    seen_cmds: list[list[str]] = []

    def _fake_docker(argv, **_kwargs):
        seen_cmds.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    scorer_doc = deterministic_cruxeval_scorer(use_docker=True, docker_runner=_fake_docker)
    res_doc = asyncio.run(scorer_doc(state_ok, SimpleNamespace(text=sample.target)))
    assert res_doc.value == 1.0 or res_doc.value == "C"
    assert seen_cmds and "--network" in seen_cmds[0] and seen_cmds[0][seen_cmds[0].index("--network") + 1] == "none"


def test_bigobench_dedup_and_shuffle_by_problem_id(tmp_path: Path) -> None:
    ds_dir = _cache_subdir(tmp_path, "facebook/bigobench")
    _write_pin(ds_dir, "facebook/bigobench")
    rows = []
    for pid in range(10):
        # 3 clustered duplicates per problem_id
        for dup in range(3):
            rows.append(
                {
                    "problem_id": f"prob_{pid:02d}",
                    "problem_description": f"def solve_{pid}(): pass # {dup}",
                    "expected_time_complexity": "O(n)",
                }
            )
    (ds_dir / "bigobench.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = load_deep_context_samples("facebook/bigobench", cache_root=tmp_path, limit=10)
    pids = [r["problem_id"] for r in loaded]
    assert len(pids) == 10
    assert len(set(pids)) == 10
    assert pids != [f"prob_{i:02d}" for i in range(10)]

    # Streaming dedup_key discards duplicate problem_ids during read before buffering
    streamed = _read_cached_rows(ds_dir, dedup_key="problem_id")
    assert len(streamed) == 10


def test_mathvista_option_letter_vs_text_normalization(tmp_path: Path) -> None:
    ds_dir = _cache_subdir(tmp_path, "ai4math/mathvista")
    _write_pin(ds_dir, "ai4math/mathvista")
    (ds_dir / "data.jsonl").write_text(
        json.dumps(
            {
                "pid": "mv_1",
                "question": "How many sides?",
                "choices": ["3", "42", "5"],
                "answer": "42",
                "image_base64": base64.b64encode(_TINY_PNG).decode("ascii"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    task = agx_vision_mathvista_task(cache_dir=str(tmp_path), limit=1)
    sample = list(task.dataset)[0]
    assert sample.metadata["options"] == ["3", "42", "5"]

    scorer = deterministic_mathvista_scorer()
    res_letter = asyncio.run(
        scorer(
            SimpleNamespace(output=SimpleNamespace(completion="Final Answer: B"), metadata=sample.metadata),
            SimpleNamespace(text=sample.target),
        )
    )
    assert res_letter.value == 1.0 or res_letter.value == "C"

    res_text = asyncio.run(
        scorer(
            SimpleNamespace(output=SimpleNamespace(completion="Final Answer: 42"), metadata=sample.metadata),
            SimpleNamespace(text=sample.target),
        )
    )
    assert res_text.value == 1.0 or res_text.value == "C"

    res_wrong = asyncio.run(
        scorer(
            SimpleNamespace(output=SimpleNamespace(completion="Final Answer: A"), metadata=sample.metadata),
            SimpleNamespace(text=sample.target),
        )
    )
    assert res_wrong.value == 0.0 or res_wrong.value == "I"

    # Single-letter target must NOT substring-match random 'b' inside prose ("believe")
    res_false_b = asyncio.run(
        scorer(
            SimpleNamespace(
                output=SimpleNamespace(completion="I believe the answer is A."),
                metadata={"options": ["alpha", "beta", "gamma"]},
            ),
            SimpleNamespace(text="B"),
        )
    )
    assert res_false_b.value == 0.0 or res_false_b.value == "I"


def test_aiperf_w4_emits_80_20_h5_multiturn_sessions(tmp_path: Path) -> None:
    w4 = WORKLOAD_PROFILES["W4"]
    ds_meta = write_aiperf_jsonl_dataset(
        w4,
        tmp_path / "w4.jsonl",
        offered_qps=0.5,
        n_steady_requests=70,
        n_warmup_requests=30,
        seed=42,
        prompt_scale=0.002,
    )
    assert ds_meta["total_records"] == 100
    assert ds_meta["total_conversations"] == 20
    assert ds_meta["warm_turns"] == 80
    assert ds_meta["cold_turns"] == 20
    assert ds_meta["warm_fraction"] == pytest.approx(0.80, abs=0.01)
    assert ds_meta["deep_gt_320k_fraction"] >= 0.30

    convs = [json.loads(ln) for ln in (tmp_path / "w4.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(len(c["turns"]) == 5 for c in convs)


def test_harbor_windows_host_runner_guards_and_cleanup(tmp_path: Path) -> None:
    assert HARBOR_SUITE_SPECS["terminal_bench_2"]["dataset_or_path"] == "terminal-bench@2.0"
    assert HARBOR_SUITE_SPECS["terminal_bench_2"]["n_tasks"] == 30
    assert HARBOR_SUITE_SPECS["terminal_bench_2_full"]["n_tasks"] == 89

    cmd = build_harbor_host_command(
        dataset_or_path="terminal-bench@2.0",
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        jobs_dir=tmp_path,
        n_tasks=89,
    )
    assert "--network" not in cmd
    assert "--ak" not in cmd
    assert cmd[cmd.index("--base-url") + 1] == "https://127.0.0.1:18443/v1"
    assert cmd[cmd.index("--api-key-name") + 1] == "OPENAI_API_KEY"
    assert cmd[cmd.index("--n-tasks") + 1] == "89"
    assert cmd[cmd.index("--agent-timeout-multiplier") + 1] == "2.0"

    with pytest.raises(ValueError, match="permanently banned"):
        build_harbor_host_command(
            dataset_or_path="terminal-bench@2.0",
            base_url="http://127.0.0.1:8096/v1",
            model="default",
            jobs_dir=tmp_path,
        )

    # Disk guard: hard abort < 30 GiB on D:
    with pytest.raises(RuntimeError, match="ABORTED_DISK_GUARD"):
        enforce_harbor_disk_guard(
            jobs_dir=tmp_path,
            d_drive=tmp_path,
            c_drive=tmp_path,
            disk_usage_fn=lambda _p: SimpleNamespace(free=20 * (1024**3)),
        )

    # Disk guard: soft prune < 45 GiB on D:
    prune_calls: list[list[str]] = []
    enforce_harbor_disk_guard(
        jobs_dir=tmp_path,
        d_drive=tmp_path,
        c_drive=tmp_path,
        disk_usage_fn=lambda _p: SimpleNamespace(free=40 * (1024**3)),
        docker_runner=lambda argv, **_kw: prune_calls.append(list(argv)) or subprocess.CompletedProcess(argv, 0, "", ""),
    )
    assert any("prune" in c for c in prune_calls)

    # Host run cleans up newly spawned Harbor containers in finally (leaving unrelated containers untouched)
    docker_calls: list[list[str]] = []
    ps_count = {"n": 0}

    def _fake_docker(argv, **_kw):
        docker_calls.append(list(argv))
        if argv[:3] == ["docker", "ps", "-a"]:
            ps_count["n"] += 1
            if ps_count["n"] == 1:
                return subprocess.CompletedProcess(argv, 0, "c_old\told_app\timg:1\t\n", "")
            return subprocess.CompletedProcess(
                argv,
                0,
                "c_old\told_app\timg:1\t\nc_crux\tagx-crux-1\tmf-agx-eval-offbox:py312\t\nc_tb2\ttb2-task-1\ttb2-img:1\t\nc_env\tfoo__abc123__env-main-1\talexgshaw/foo:20251031\t\n",
                "",
            )
        return subprocess.CompletedProcess(argv, 0, "", "")

    class _FakePopen:
        pid = 999999

        def communicate(self, timeout: float = 0.0):
            job_res = tmp_path / "t1" / "result.json"
            job_res.parent.mkdir(parents=True, exist_ok=True)
            job_res.write_text(json.dumps({"task_id": "t1", "resolved": True, "duration_sec": 2.5}), encoding="utf-8")
            return ("ok", "")

        returncode = 0

    res = run_harbor_host_suite(
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        jobs_dir=tmp_path,
        n_tasks=30,
        disk_usage_fn=lambda _p: SimpleNamespace(free=100 * (1024**3)),
        docker_runner=_fake_docker,
        popen_fn=lambda *_a, **_kw: _FakePopen(),
    )
    assert len(res) == 1 and res[0]["passed"] is True
    assert any(
        c[:3] == ["docker", "rm", "-f"] and "c_tb2" in c and "c_env" in c and "c_old" not in c and "c_crux" not in c
        for c in docker_calls
    )


def test_parse_harbor_job_results_v027_schema(tmp_path: Path) -> None:
    job_dir = tmp_path / "2026-12-08__04-26-40"
    job_dir.mkdir(parents=True)
    # Root job-level result.json with stats must be skipped
    (job_dir / "result.json").write_text(json.dumps({"stats": {"n_trials": 1}}), encoding="utf-8")
    trial_dir = job_dir / "adaptive-rejection-sampler__DtMak8y"
    trial_dir.mkdir()
    (trial_dir / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "adaptive-rejection-sampler__DtMak8y",
                "task_name": "adaptive-rejection-sampler",
                "task_id": {"path": "adaptive-rejection-sampler"},
                "started_at": "2026-12-08T04:26:40Z",
                "finished_at": "2026-12-08T04:28:55Z",
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    rows = parse_harbor_job_results(job_dir)
    assert len(rows) == 1
    assert rows[0]["task_id"] == "adaptive-rejection-sampler"
    assert rows[0]["passed"] is True
    assert rows[0]["wall_s"] == pytest.approx(135.0)


def test_harbor_network_cleanup_scopes_to_harbor_nets(tmp_path: Path) -> None:
    docker_calls: list[list[str]] = []
    net_count = {"n": 0}

    def _fake_docker(argv, **_kw):
        docker_calls.append(list(argv))
        if argv[:3] == ["docker", "network", "ls"]:
            net_count["n"] += 1
            if net_count["n"] == 1:
                return subprocess.CompletedProcess(argv, 0, "n_bridge\tbridge\t\n", "")
            return subprocess.CompletedProcess(
                argv,
                0,
                "n_bridge\tbridge\t\nn_other\tmy_custom_net\t\nn_harbor\tcompile-compcert__jezemhm__env_default\t\n",
                "",
            )
        return subprocess.CompletedProcess(argv, 0, "", "")

    class _FakePopen:
        pid = 999999

        def communicate(self, timeout: float = 0.0):
            job_res = tmp_path / "t1" / "result.json"
            job_res.parent.mkdir(parents=True, exist_ok=True)
            job_res.write_text(json.dumps({"task_id": "t1", "resolved": True, "duration_sec": 2.0}), encoding="utf-8")
            return ("ok", "")

        returncode = 0

    run_harbor_host_suite(
        base_url="https://127.0.0.1:18443/v1",
        model="default",
        jobs_dir=tmp_path,
        n_tasks=30,
        disk_usage_fn=lambda _p: SimpleNamespace(free=100 * (1024**3)),
        docker_runner=_fake_docker,
        popen_fn=lambda *_a, **_kw: _FakePopen(),
    )
    assert any(
        c[:3] == ["docker", "network", "rm"] and "n_harbor" in c and "n_bridge" not in c and "n_other" not in c
        for c in docker_calls
    )
