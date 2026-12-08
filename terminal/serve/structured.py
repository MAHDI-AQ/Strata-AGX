"""JSON response formats at the HTTP boundary: prompt once, validate before delivery.

The native engine has no grammar decoder. Failed generations are errors, never
silently retried or returned as successful structured output.

`json_object` needs only the standard library. `json_schema` requires `jsonschema`
and fails loud with `StructuredOutputError` if that package is not installed, never
silently degrading schema validation to an unchecked object check.
"""
import json
import threading


class StructuredOutputError(RuntimeError):
    def __init__(self, message: str, *, finish_reason: str | None = None):
        super().__init__(message)
        self.finish_reason = finish_reason


class _ObjectOnly:
    """The validator for json_object: one JSON object."""

    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _ObjectError()


class _ObjectError:
    absolute_path = ()
    message = "the answer is not a JSON object"


class _Repairing:
    """A validator that also tells validated_json to repair invalid LaTeX backslash escapes inside JSON strings
    (response_format "repair_latex_escapes": true, #2893)."""
    repair_escapes = True

    def __init__(self, inner):
        self.inner = inner

    def iter_errors(self, value):
        return self.inner.iter_errors(value)


_HEX = "0123456789abcdefABCDEF"


def repair_latex_escapes(text: str) -> str:
    r"""Inside JSON string literals, double backslashes that start LaTeX macros or invalid JSON escapes while
    keeping outside-string bytes untouched.

    Preserves `\\`, `\"`, `\/`, `\n`, `\r`, `\t`, and valid `\uXXXX` escapes inside strings; doubles `\b` and `\f`
    when followed by ASCII letters (`\beta`, `\begin`, `\frac`, `\forall`) so LaTeX macros do not silently parse as
    backspace or formfeed control characters; and doubles all invalid escapes (`\alpha`, malformed `\u12`, trailing `\`).
    """
    out = []
    i, n = 0, len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            i += 1
            continue
        if ch == '"':
            out.append(ch)
            in_str = False
            i += 1
            continue
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < n else ""
        after = text[i + 2] if i + 2 < n else ""
        if nxt in ("\\", '"', "/", "n", "r", "t"):
            out.append(ch + nxt)
            i += 2
        elif nxt in ("b", "f"):
            if after.isascii() and after.isalpha():
                out.append("\\\\")
                i += 1
            else:
                out.append(ch + nxt)
                i += 2
        elif nxt == "u" and n >= i + 6 and all(c in _HEX for c in text[i + 2:i + 6]):
            out.append(text[i:i + 6])
            i += 6
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


_jsonschema = None                     # (validators, SchemaError, Registry, NoSuchResource), False when not installed
_jsonschema_lock = threading.Lock()


def jsonschema_modules():
    """jsonschema, imported on first use; None when it is not installed."""
    global _jsonschema
    with _jsonschema_lock:
        if _jsonschema is None:
            try:
                from jsonschema import validators
                from jsonschema.exceptions import SchemaError
                from referencing import Registry
                from referencing.exceptions import NoSuchResource
                _jsonschema = (validators, SchemaError, Registry, NoSuchResource)
            except ImportError:
                _jsonschema = False
        return _jsonschema or None


def _only_objects(node, root, refs=()):
    """True when every value `node` accepts is a JSON object, so "return one JSON object" stays true.

    `type: object`, an anyOf/oneOf whose branches all qualify (e.g. a root union of object shapes, which llama.cpp's
    grammar path accepts and apps send), an allOf with a qualifying member, or a local `$ref` to one of these.
    Anything that can also be an array, string, number, boolean or null (including `type: ["object", "null"]`) is
    not, and a `$ref` cycle never qualifies.
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == "object":
        return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in refs:
        target = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return _only_objects(target, root, refs + (ref,))
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches and all(_only_objects(b, root, refs) for b in branches):
            return True
    branches = node.get("allOf")
    return isinstance(branches, list) and any(_only_objects(b, root, refs) for b in branches)


def prepare_format(response_format, messages, with_tools=False):
    if response_format is None:
        return messages, None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return messages, None
    if kind == "json_object":
        schema = {"type": "object"}
        modules = None                 # the standard library is enough for "one JSON object"
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a schema object")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise ValueError("response_format.json_schema needs a name")
        if "strict" in spec and not isinstance(spec["strict"], bool):
            raise ValueError("response_format.json_schema.strict must be boolean")
        schema = spec["schema"]
        if not _only_objects(schema, schema):
            raise ValueError("response_format schema must accept only JSON objects at its root "
                             "(type object, or anyOf/oneOf of object schemas)")
        modules = jsonschema_modules()
    else:
        raise ValueError("response_format.type must be text, json_object or json_schema")

    def check_refs(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("$ref", "$dynamicRef") and isinstance(value, str) and not value.startswith("#"):
                    raise ValueError("response_format supports only local schema references (#...)")
                check_refs(value)
        elif isinstance(node, list):
            for value in node:
                check_refs(value)
    check_refs(schema)
    if kind == "json_object":
        validator = _ObjectOnly()
    elif modules is None:
        raise StructuredOutputError("response_format json_schema requires the 'jsonschema' package")
    else:
        validators, SchemaError, Registry, NoSuchResource = modules

        def no_remote(uri):
            raise NoSuchResource(ref=uri)

        try:
            cls = validators.validator_for(schema)
            cls.check_schema(schema)
            validator = cls(schema, registry=Registry(retrieve=no_remote))
        except SchemaError as exc:
            raise ValueError(f"invalid response_format schema: {exc.message}") from exc
    directive = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
                 "No Markdown, headings, code fences, commentary, or text outside the JSON. "
                 "Use every required field, correct types, and only allowed fields. "
                 "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n" +
                 json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    if with_tools:
        # /v1/responses (#782): the schema is for the final answer; a turn that calls a tool is not an answer
        directive += ("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "
                      "what you write once you are done with the tools.")
    if response_format.get("repair_latex_escapes") is True:
        validator = _Repairing(validator)
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content") or ""
        if isinstance(content, list):
            messages[0]["content"] = content + [{"type": "text", "text": directive}]
        else:
            messages[0]["content"] = content + "\n\n" + directive
    else:
        messages.insert(0, {"role": "system", "content": directive})
    return messages, validator


def _strip_thinking(text: str) -> str:
    """Strip `<think>...</think>` blocks and prompt-opened `...</think>` prefixes without touching
    `<think>` or `</think>` literals inside JSON string values. Returns `""` on an unclosed `<think>`."""
    s = text or ""
    if "<think>" not in s and "</think>" not in s:
        return s

    # Pass 1: remove `<think>...</think>` blocks where `<think>` is outside JSON string literals.
    # String tracking is active only inside `{...}` (`depth > 0`) so free-form prose quotes cannot mask `<think>`.
    buf = []
    i, n = 0, len(s)
    depth = 0
    in_str = False
    esc = False
    while i < n:
        if not in_str and s.startswith("<think>", i):
            close = s.find("</think>", i + 7)
            if close == -1:
                return ""
            i = close + 8
            continue
        ch = s[i]
        if depth > 0:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"' or ch == "\n":
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth = max(0, depth - 1)
        elif ch == "{":
            depth = 1
        buf.append(ch)
        i += 1
    s = "".join(buf)

    if "</think>" not in s:
        return s

    # Pass 2: only strip prompt-opened `</think>` when it appears outside JSON string literals (`not in_str`).
    # Raw newlines cannot appear inside valid RFC 8259 JSON string literals, so resetting `in_str` on `\n`
    # keeps prose/reasoning quotes from masking a closing `</think>` while preserving literal `"</think>"`
    # inside JSON string values (even after leading prose or prompt-opened reasoning).
    depth = 0
    in_str = False
    esc = False
    last_close_end = -1
    i, n = 0, len(s)
    while i < n:
        if not in_str and s.startswith("</think>", i):
            last_close_end = i + 8
            depth = 0
            i += 8
            continue
        ch = s[i]
        if depth > 0:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"' or ch == "\n":
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth = max(0, depth - 1)
        elif ch == "{":
            depth = 1
        i += 1
    return s[last_close_end:] if last_close_end != -1 else s


def extract_json(text: str) -> str:
    """The first JSON object in `text` (after stripping `<think>` reasoning): a ```-fenced block's inside
    when there is one, else the text from its first `{`.  Empty when there is nothing to take or when an
    unclosed `<think>` never completed.  The server's json_schema logprobs alignment reads the model's
    own JSON form with it."""
    s = _strip_thinking(text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        first = s.find("\n")
        if first != -1:
            end = s.find("```", first + 1)
            if end != -1:
                s = s[first + 1:end].strip()
    start = s.find("{")
    if start == -1:
        return s
    for i, ch in enumerate(s[:start]):
        if ch != "[":
            continue
        if not s[i + 1:start].replace("[", "").strip():
            return s[i:]
        try:
            value, end = json.JSONDecoder().raw_decode(s, i)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, list) and end > start:
            return s[i:end]
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "\"":
                in_str = False
        else:
            if ch == "\"":
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
    return s[start:]


def validated_json(text, validator, finish):
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    def constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    if finish != "stop":
        raise StructuredOutputError(
            f"structured output was incomplete (finish_reason={finish}); increase the output budget",
            finish_reason=finish,
        )
    extracted = extract_json(text)
    repair_on = bool(getattr(validator, "repair_escapes", False))
    repaired_candidate = repair_latex_escapes(extracted) if repair_on else extracted
    try:
        if repair_on and repaired_candidate != extracted:
            # LaTeX `\beta` / `\frac` inside a JSON string would otherwise parse silently as `\x08` / `\x0c`.
            value = json.loads(repaired_candidate, object_pairs_hook=pairs, parse_constant=constant)
            canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            print("[strata] structured output: repaired backslashes that were not valid JSON escapes", flush=True)
        else:
            value = json.loads(extracted, object_pairs_hook=pairs, parse_constant=constant)
            canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        raise StructuredOutputError(f"model did not return valid JSON: {exc}", finish_reason=finish) from exc
    try:
        error = next(validator.iter_errors(value), None)
    except Exception as exc:
        raise StructuredOutputError(f"could not validate structured output: {exc}", finish_reason=finish) from exc
    if error is not None:
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        raise StructuredOutputError(
            f"model output failed the JSON Schema at {path}: {error.message}",
            finish_reason=finish,
        )
    return canonical
