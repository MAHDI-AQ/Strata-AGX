"""Deterministic greedy sampling (`temperature <= 0.0`) sidecar for Strata-AGX.

Fixes two evaluation-determinism leaks without adding upstream hunks to
`terminal/serve/server.py`:
  1. Strips inherited stochastic sampling keys (`top_p`, `top_k`, `min_p`,
     `seed`, and repetition/presence/frequency penalties) in
     `StrataEngine.sampling_keys` whenever `temperature <= 0.0`, keeping greedy
     requests cleanly coalesced and deterministic.
  2. Suppresses `reasoning_loop_recovery` (and logs the suppression) for
     explicit `temperature <= 0.0` evaluation requests using a thread- and
     generator-safe `ContextVar`, so concurrent sampled (`temperature > 0`)
     requests on the same `Service` instance retain normal loop recovery.
"""
from __future__ import annotations

import contextvars
from typing import Any

GREEDY_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "repeat_penalty",
        "penalty_last_n",
        "repeat_last_n",
    }
)

_GREEDY_DISABLE_RECOVERY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_agx_greedy_disable_recovery",
    default=False,
)


def is_explicit_greedy(sampling: Any) -> bool:
    """Return True when `sampling` explicitly sets numeric `temperature <= 0.0`."""
    if not isinstance(sampling, dict):
        return False
    t = sampling.get("temperature")
    return isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0


def strip_greedy_sampling_dict(sampling: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of `sampling` with stochastic/penalty keys stripped."""
    if not any(k in sampling for k in GREEDY_STRIP_KEYS):
        return sampling
    return {k: v for k, v in sampling.items() if k not in GREEDY_STRIP_KEYS}


class _GreedyLoopRecoveryDescriptor:
    """Per-request `ContextVar`-aware descriptor for `Service.reasoning_loop_recovery`."""

    _ATTR = "_agx_reasoning_loop_recovery"

    def __get__(self, inst: Any, owner: Any = None) -> Any:
        if inst is None:
            return self
        if _GREEDY_DISABLE_RECOVERY.get():
            return False
        if self._ATTR in inst.__dict__:
            return inst.__dict__[self._ATTR]
        return inst.__dict__.get("reasoning_loop_recovery", False)

    def __set__(self, inst: Any, value: Any) -> None:
        inst.__dict__[self._ATTR] = value


def _wrap_greedy_gen(gen: Any):
    """Drive `gen` while keeping `_GREEDY_DISABLE_RECOVERY` active on each step."""
    mode = "next"
    arg: Any = None
    try:
        while True:
            tok = _GREEDY_DISABLE_RECOVERY.set(True)
            try:
                if mode == "next":
                    item = next(gen)
                elif mode == "send":
                    item = gen.send(arg)
                else:
                    item = gen.throw(arg)
            except StopIteration as stop:
                return stop.value
            finally:
                _GREEDY_DISABLE_RECOVERY.reset(tok)
            try:
                arg = yield item
                mode = "send"
            except GeneratorExit:
                tok_close = _GREEDY_DISABLE_RECOVERY.set(True)
                try:
                    gen.close()
                finally:
                    _GREEDY_DISABLE_RECOVERY.reset(tok_close)
                raise
            except BaseException as exc:
                arg = exc
                mode = "throw"
    finally:
        tok_end = _GREEDY_DISABLE_RECOVERY.set(True)
        try:
            gen.close()
        except Exception:
            pass
        finally:
            _GREEDY_DISABLE_RECOVERY.reset(tok_end)


def install(server_ns: dict[str, Any]) -> None:
    """Idempotently install greedy sampling sanitization onto `serve.server`."""
    if server_ns.get("_agx_greedy_sampling_installed"):
        return

    StrataEngine = server_ns["StrataEngine"]
    Service = server_ns["Service"]

    orig_sampling_keys = StrataEngine.sampling_keys

    @staticmethod
    def _agx_greedy_sampling_keys(
        sampling: dict,
        *,
        hy4: bool = False,
        inkling: bool = False,
        ling32: bool = False,
        split: bool = False,
        nemochonk: bool = False,
        muse: bool = False,
    ) -> str:
        eff = sampling
        if not (nemochonk or muse or ling32) and is_explicit_greedy(sampling):
            eff = strip_greedy_sampling_dict(sampling)
        return orig_sampling_keys(
            eff,
            hy4=hy4,
            inkling=inkling,
            ling32=ling32,
            split=split,
            nemochonk=nemochonk,
            muse=muse,
        )

    StrataEngine.sampling_keys = _agx_greedy_sampling_keys

    if not isinstance(getattr(Service, "reasoning_loop_recovery", None), _GreedyLoopRecoveryDescriptor):
        Service.reasoning_loop_recovery = _GreedyLoopRecoveryDescriptor()

    orig_run = Service.run

    def _agx_greedy_run(
        self,
        ids,
        thinking,
        tools,
        max_new,
        sampling,
        cancel,
        *args,
        **kwargs,
    ):
        raw = bool(kwargs.get("raw", False))
        recovery_cfg = (
            self.__dict__["_agx_reasoning_loop_recovery"]
            if "_agx_reasoning_loop_recovery" in self.__dict__
            else self.__dict__.get("reasoning_loop_recovery", False)
        )
        suppress = (
            not raw
            and is_explicit_greedy(sampling)
            and bool(recovery_cfg)
        )
        if not suppress:
            return orig_run(
                self,
                ids,
                thinking,
                tools,
                max_new,
                sampling,
                cancel,
                *args,
                **kwargs,
            )
        self._agx_greedy_loop_recovery_suppressed = (
            int(getattr(self, "_agx_greedy_loop_recovery_suppressed", 0)) + 1
        )
        print(
            "[strata-agx] greedy eval request (temperature<=0.0): "
            "reasoning_loop_recovery disabled for deterministic decoding",
            flush=True,
        )
        tok = _GREEDY_DISABLE_RECOVERY.set(True)
        try:
            gen = orig_run(
                self,
                ids,
                thinking,
                tools,
                max_new,
                sampling,
                cancel,
                *args,
                **kwargs,
            )
        finally:
            _GREEDY_DISABLE_RECOVERY.reset(tok)
        return _wrap_greedy_gen(gen)

    Service.run = _agx_greedy_run
    server_ns["_agx_greedy_sampling_installed"] = True
