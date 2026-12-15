# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WiSP v1 co-activation tables. Only routing statistics cross run boundaries."""

import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path

import ijson


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CoactivationTable:
    def __init__(self, widths: list[int], model: str | None = None):
        self.widths = widths
        self.model = model
        self.counts: defaultdict[tuple[int, int, int], Counter[int]] = defaultdict(
            Counter
        )
        self.marginals: Counter[tuple[int, int]] = Counter()
        self.steps = 0
        self.checkpoint_sha256: str | None = None

    def record(self, seen: Mapping[int, set[int]]) -> None:
        """Count each expert at most once per layer and forward step."""
        for src, experts in seen.items():
            for expert in experts:
                self.marginals[src, expert] += 1
                for dst, others in seen.items():
                    if dst > src:
                        self.counts[src, expert, dst].update(others)
        self.steps += 1

    def save(self, path: Path, *, metadata: dict | None = None) -> str:
        """Stream sorted v1 rows. Publish once, without overwriting a checkpoint."""
        path = Path(path)
        if not self.steps or not self.counts:
            raise ValueError("No cross-layer observations. Include real decode steps.")
        header = {
            "schema_version": 1,
            "num_steps_observed": self.steps,
            "model": self.model,
            "experts_per_layer": self.widths,
            "metadata": metadata or {},
            "marginals": [[*key, n] for key, n in sorted(self.marginals.items())],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            with temporary.open("wb") as raw:
                # Suppress timestamp and filename for byte-identical re-exports.
                compressed = (
                    gzip.GzipFile(
                        filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=3
                    )
                    if path.suffix == ".gz"
                    else nullcontext(raw)
                )
                with compressed as stream:
                    stream.write(
                        json.dumps(
                            header, sort_keys=True, separators=(",", ":")
                        ).encode()[:-1]
                    )
                    stream.write(b',"pairs":[\n')
                    separator = b""
                    for (src, expert, dst), row in sorted(self.counts.items()):
                        if not row:
                            continue
                        stream.write(
                            separator
                            + b",\n".join(
                                f"[{src},{expert},{dst},{other},{n}]".encode()
                                for other, n in sorted(row.items())
                            )
                        )
                        separator = b",\n"
                    stream.write(b"\n]}\n")
            digest = file_sha256(temporary)
            os.link(temporary, path)
            return digest
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, path: Path, expected_sha256: str | None = None) -> None:
        """Load a new table. Legacy v1 files may lack model and layer metadata."""
        path = Path(path)
        if self.counts or self.marginals or self.steps:
            raise ValueError("Load a checkpoint into a fresh predictor")
        with path.open("rb") as raw:
            digest = hashlib.sha256()
            for chunk in iter(lambda: raw.read(4 << 20), b""):
                digest.update(chunk)
            self.checkpoint_sha256 = digest.hexdigest()
            if expected_sha256 and self.checkpoint_sha256 != expected_sha256:
                raise ValueError("WiSP checkpoint SHA-256 mismatch")
            raw.seek(0)
            reader = (
                gzip.GzipFile(fileobj=raw, mode="rb")
                if path.suffix == ".gz"
                else nullcontext(raw)
            )
            with reader as stream:
                self._read(stream)

    def _read(self, stream):
        # A dense Qwen3.5 table can hold over 50 million pairs. Avoid keeping
        # a second copy as nested lists. Original WiSP writes marginals last.
        header = ijson.common.ObjectBuilder()

        def pair_events():
            for key, event, value in ijson.parse(stream):
                if key.startswith("pairs."):
                    yield key, event, value
                else:
                    header.event(event, value)

        def valid(layer, expert):
            return 0 <= layer < len(self.widths) and 0 <= expert < self.widths[layer]

        def validate(row, width):
            if (
                not isinstance(row, list)
                or len(row) != width
                or any(type(x) is not int for x in row)
                or row[-1] <= 0
            ):
                raise ValueError("Invalid WiSP checkpoint row")

        for row in ijson.items(pair_events(), "pairs.item"):
            validate(row, 5)
            src, expert, dst, other, n = row
            if (
                not valid(src, expert)
                or not valid(dst, other)
                or src >= dst
                or other in self.counts[src, expert, dst]
            ):
                raise ValueError("Invalid WiSP expert pair")
            self.counts[src, expert, dst][other] = n
        data = header.value
        if not isinstance(data, dict) or data.get("schema_version", 1) != 1:
            raise ValueError("Unknown WiSP co-occurrence table version")
        if self.model and data.get("model") not in (None, self.model):
            raise ValueError("WiSP checkpoint targets a different model")
        if data.get("experts_per_layer", self.widths) != self.widths:
            raise ValueError("WiSP checkpoint layer geometry mismatch")
        self.steps = data.get("num_steps_observed", 0)
        if type(self.steps) is not int or self.steps < 0:
            raise ValueError("Invalid WiSP observation count")

        if not self.counts or not isinstance(data.get("pairs"), list):
            raise ValueError("Expected nonempty WiSP pairs")
        if not isinstance(data.get("marginals"), list) or not data["marginals"]:
            raise ValueError("Expected nonempty WiSP marginals")
        for row in data["marginals"]:
            validate(row, 3)
            layer, expert, n = row
            if (
                not valid(layer, expert)
                or (layer, expert) in self.marginals
                or (self.steps and n > self.steps)
            ):
                raise ValueError("Invalid WiSP marginal")
            self.marginals[layer, expert] = n
        for (src, expert, _), counts in self.counts.items():
            if max(counts.values()) > self.marginals[src, expert]:
                raise ValueError("WiSP pair count exceeds source marginal")
