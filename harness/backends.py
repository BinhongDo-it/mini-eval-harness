"""Model backends behind one interface.

chat(messages, tools, params) returns a normalised dict:
    content       final text (may be empty when the model calls tools)
    tool_calls    [{"id", "name", "arguments": dict}]
    usage         {"prompt_tokens", "completion_tokens"}
    latency_s     wall time of the call (the recorded one when served from cache)
    assistant     the assistant message to append to the history verbatim

Backends:
    ollama:<model>          local Ollama server, /api/chat (tools supported)
    openai:<model>@<url>    any OpenAI-compatible server (llama.cpp server, LM Studio, vLLM)
    scripted:<policy>       deterministic Python policy (tests, CI, pipeline checks)

Every backend is wrapped in CachedBackend. With offline=True a cache miss
raises instead of calling the model: that is the default for CI, so a default
run never reaches a live endpoint.
"""

import json
import time
import urllib.error
import urllib.request

from .cache import request_key


class LiveCallBlocked(RuntimeError):
    pass


class BackendError(RuntimeError):
    pass


def _post(url, body, timeout):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise BackendError("%s: %s" % (url, e))


class OllamaBackend:
    def __init__(self, model, host="http://127.0.0.1:11434", timeout=600):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout

    def ident(self):
        return {"backend": "ollama", "model": self.model}

    def chat(self, messages, tools=None, params=None):
        p = dict(params or {})
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": p.get("temperature", 0),
                            "num_ctx": p.get("num_ctx", 16384),
                            "seed": p.get("seed", 0),
                            "num_predict": p.get("max_tokens", 2048)}}
        if "think" in p:
            body["think"] = p["think"]
        if p.get("json"):
            body["format"] = "json"
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        t0 = time.perf_counter()
        r = _post(self.host + "/api/chat", body, self.timeout)
        dt = time.perf_counter() - t0
        msg = r.get("message", {})
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"_unparsed": args}
            calls.append({"id": "call_%d" % i, "name": fn.get("name"), "arguments": args})
        return {"content": msg.get("content") or "", "tool_calls": calls,
                "usage": {"prompt_tokens": r.get("prompt_eval_count", 0),
                          "completion_tokens": r.get("eval_count", 0)},
                "latency_s": dt, "assistant": msg}

    @staticmethod
    def tool_message(call, content):
        return {"role": "tool", "tool_name": call["name"], "content": content}


class OpenAICompatBackend:
    def __init__(self, model, base_url="http://127.0.0.1:8080", timeout=600):
        self.model, self.base, self.timeout = model, base_url.rstrip("/"), timeout

    def ident(self):
        return {"backend": "openai", "model": self.model, "base": self.base}

    def chat(self, messages, tools=None, params=None):
        p = dict(params or {})
        body = {"model": self.model, "messages": messages,
                "temperature": p.get("temperature", 0), "seed": p.get("seed", 0),
                "max_tokens": p.get("max_tokens", 2048)}
        if p.get("json"):
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        t0 = time.perf_counter()
        r = _post(self.base + "/v1/chat/completions", body, self.timeout)
        dt = time.perf_counter() - t0
        msg = (r.get("choices") or [{}])[0].get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {"_unparsed": fn.get("arguments")}
            calls.append({"id": c.get("id"), "name": fn.get("name"), "arguments": args})
        u = r.get("usage") or {}
        return {"content": msg.get("content") or "", "tool_calls": calls,
                "usage": {"prompt_tokens": u.get("prompt_tokens", 0),
                          "completion_tokens": u.get("completion_tokens", 0)},
                "latency_s": dt, "assistant": msg}

    @staticmethod
    def tool_message(call, content):
        return {"role": "tool", "tool_call_id": call["id"], "content": content}


class ScriptedBackend:
    """A deterministic policy instead of a model. Policies live in harness.scripted."""

    def __init__(self, policy):
        from . import scripted
        if policy not in scripted.POLICIES:
            raise ValueError("unknown scripted policy %r; have %s" % (policy, sorted(scripted.POLICIES)))
        self.policy_name = policy
        self.policy = scripted.POLICIES[policy]

    def ident(self):
        return {"backend": "scripted", "policy": self.policy_name}

    def chat(self, messages, tools=None, params=None):
        t0 = time.perf_counter()
        out = self.policy(messages, tools or [], params or {})
        calls = [dict(c, id=c.get("id") or "call_%d" % i) for i, c in enumerate(out.get("tool_calls", []))]
        assistant = {"role": "assistant", "content": out.get("content", "")}
        if calls:
            assistant["tool_calls"] = [{"id": c["id"], "function": {"name": c["name"], "arguments": c["arguments"]}}
                                       for c in calls]
        return {"content": out.get("content", ""), "tool_calls": calls,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                "latency_s": time.perf_counter() - t0, "assistant": assistant}

    @staticmethod
    def tool_message(call, content):
        return {"role": "tool", "tool_call_id": call["id"], "tool_name": call["name"], "content": content}


class CachedBackend:
    def __init__(self, inner, cache, offline=False):
        self.inner, self.cache, self.offline = inner, cache, offline

    def ident(self):
        return self.inner.ident()

    def tool_message(self, call, content):
        return self.inner.tool_message(call, content)

    def chat(self, messages, tools=None, params=None):
        key = request_key({"id": self.inner.ident(), "messages": messages,
                           "tools": tools or [], "params": params or {}})
        hit = self.cache.get(key)
        if hit is not None:
            hit["cached"] = True
            return hit
        if self.offline and not isinstance(self.inner, ScriptedBackend):
            raise LiveCallBlocked("cache miss in offline mode for %s" % (self.inner.ident(),))
        out = self.inner.chat(messages, tools, params)
        out["cached"] = False
        self.cache.put(key, out)
        return out


def make_backend(spec, cache, offline=False, timeout=600):
    """'ollama:qwen3:14b', 'openai:model@http://127.0.0.1:8080', 'scripted:reference'."""
    kind, _, rest = spec.partition(":")
    if kind == "ollama":
        inner = OllamaBackend(rest, timeout=timeout)
    elif kind == "openai":
        model, _, url = rest.partition("@")
        inner = OpenAICompatBackend(model, url or "http://127.0.0.1:8080", timeout=timeout)
    elif kind == "scripted":
        inner = ScriptedBackend(rest)
    else:
        raise ValueError("unknown backend spec %r" % spec)
    return CachedBackend(inner, cache, offline=offline)
