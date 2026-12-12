"""Content-addressed on-disk cache for model calls.

The key is the SHA-256 of the full request (backend, model, parameters,
messages, tool schemas). A re-run with the same request reads the stored
response and its recorded latency instead of calling the model again, so
re-scoring, re-reporting and grader changes cost nothing.
"""

import hashlib
import json
import os
import tempfile


def request_key(payload):
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, key):
        return os.path.join(self.root, key[:2], key + ".json")

    def get(self, key):
        p = self._path(key)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                self.hits += 1
                return json.load(f)
        self.misses += 1
        return None

    def put(self, key, value):
        p = self._path(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)

    def stats(self):
        return {"hits": self.hits, "misses": self.misses}
