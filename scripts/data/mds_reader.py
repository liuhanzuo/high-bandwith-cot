"""Minimal reader for uncompressed MosaicML MDS shards (ProLong samples) without the `streaming` package.

Shard layout: uint32 num_samples, uint32[num_samples+1] byte offsets, then samples. Each sample starts
with one uint32 size per variable-size column (in column order), followed by the column payloads.
For the ProLong columns (domain:str, indices:ndarray, input_ids:ndarray:uint32, length:uint64) the token
array is the last 4*length bytes of the input_ids payload (any ndarray header precedes it).
"""
import json
import struct
from pathlib import Path

import numpy as np


def iter_samples(root):
    root = Path(root)
    index = json.loads((root / "index.json").read_text())
    for shard in index["shards"]:
        names, sizes = shard["column_names"], shard["column_sizes"]
        data = (root / shard["raw_data"]["basename"]).read_bytes()
        count = struct.unpack_from("<I", data, 0)[0]
        offsets = np.frombuffer(data, dtype="<u4", count=count + 1, offset=4)
        variable = [i for i, s in enumerate(sizes) if s is None]
        for k in range(count):
            start, end = int(offsets[k]), int(offsets[k + 1])
            var_sizes = struct.unpack_from("<" + "I" * len(variable), data, start)
            pos = start + 4 * len(variable)
            payload = {}
            vi = 0
            for i, name in enumerate(names):
                size = var_sizes[vi] if sizes[i] is None else sizes[i]
                if sizes[i] is None:
                    vi += 1
                payload[name] = data[pos:pos + size]
                pos += size
            assert pos == end, "MDS sample size mismatch"
            length = struct.unpack("<Q", payload["length"])[0]
            ids = np.frombuffer(payload["input_ids"][-4 * length:], dtype="<u4")
            yield {"domain": payload["domain"].decode("utf-8", "replace"), "input_ids": ids, "length": length}
