"""Row surgery on the bundle's ``.tflite`` sections.

The converter writes a small flatbuffer (the graph) followed by the weights,
which the graph addresses by file offset (``Buffer.offset`` / ``size``,
metadata ``buffer_location = outside flatbuffers``).  So a section can be
edited without loading it: the graph is unpacked to objects, changed, packed
again, and every weight that was not touched is copied from the old file
byte for byte.

Three edits are made, all of the same kind (:func:`trim_lookup`,
:func:`trim_output_layer`): a tensor with one row per vocabulary token keeps
only the rows in ``keep``, and one index constant keeps the graph's interface
in the original 262,144 ids.

* ``EMBEDDING_LOOKUP(ids, table)`` becomes
  ``EMBEDDING_LOOKUP(GATHER(row_of, ids), table[keep])``; a dropped id reads
  the ``<unk>`` row (the reduced tokenizer never produces one).
* ``logits = FULLY_CONNECTED(x, lm_head)`` becomes
  ``GATHER(FULLY_CONNECTED(x, lm_head[keep]), row_of, axis=2) + mask``, where
  ``mask`` is 0 for a kept id and ``-1e4`` for a dropped one.

Rows of a block-wise int4 tensor are independent: 4 bits per weight packed
row-major, and one float16 scale per block of 32 in a second tensor with the
same row count.  Cutting a row from both leaves every other row's values
exactly as they were.

Needs ``ai-edge-litert`` for the schema classes (not the interpreter).
"""

from __future__ import annotations

import mmap
from pathlib import Path

#: Offsets 0 and 1 mean "no data outside the flatbuffer" (schema.fbs).
_EXTERNAL = 1
_ALIGN = 64
#: Logit of a dropped token.  Real logits stay within a few tens; float16
#: activations (a GPU backend) hold this without overflow.
DROPPED_LOGIT = -1.0e4


def _schema():
    from ai_edge_litert import schema_py_generated as schema

    return schema


def _pack_buffer(buffer, builder):
    """``BufferT.Pack`` with the 16-byte alignment the schema asks for.

    The generated Python code ignores ``force_align: 16`` on ``Buffer.data``;
    kernels read these bytes as int32 / float32 in place.
    """
    import numpy as np

    S = _schema()
    data = None
    if buffer.data is not None:
        raw = np.asarray(buffer.data, dtype=np.uint8).tobytes()
        builder.StartVector(1, len(raw), 16)
        builder.head = builder.Head() - len(raw)
        builder.Bytes[builder.Head():builder.Head() + len(raw)] = raw
        builder.vectorNumElems = len(raw)
        data = builder.EndVector()
    S.BufferStart(builder)
    if data is not None:
        S.BufferAddData(builder, data)
    S.BufferAddOffset(builder, buffer.offset)
    S.BufferAddSize(builder, buffer.size)
    return S.BufferEnd(builder)


class Model:
    """One ``.tflite`` file, graph unpacked, weights left on disk."""

    def __init__(self, path: Path) -> None:
        self.schema = _schema()
        self.path = Path(path)
        self._file = open(self.path, "rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.root = self.schema.ModelT.InitFromPackedBuf(self._map, 0)
        #: buffer index -> new bytes for a weight stored outside the flatbuffer
        self.replaced: dict[int, bytes] = {}
        for graph in self.root.subgraphs:
            for op in graph.operators:
                if op.largeCustomOptionsOffset > _EXTERNAL:
                    raise ValueError("operator options outside the flatbuffer are not handled")

    def close(self) -> None:
        self.root = None
        self.replaced.clear()
        try:
            self._map.close()
        except BufferError:
            pass  # arrays of the unpacked graph still point into the map; it closes with them
        self._file.close()

    # ---- reading -----------------------------------------------------------

    def graph(self, signature: str):
        for sig in self.root.signatureDefs:
            if sig.signatureKey.decode() == signature:
                return self.root.subgraphs[sig.subgraphIndex]
        raise KeyError(f"{self.path.name} has no signature {signature!r}")

    def signatures(self) -> list[str]:
        return [sig.signatureKey.decode() for sig in self.root.signatureDefs]

    def rows(self, graph, tensor: int):
        """A ``[rows, bytes per row]`` view of a 2-D weight stored outside the flatbuffer."""
        import numpy as np

        t = graph.tensors[tensor]
        buffer = self.root.buffers[t.buffer]
        if buffer.offset <= _EXTERNAL:
            raise ValueError(f"tensor {tensor} is not stored outside the flatbuffer")
        count = int(t.shape[0])
        if buffer.size % count:
            raise ValueError(f"tensor {tensor}: {buffer.size} bytes do not divide into {count} rows")
        return np.frombuffer(self._map, dtype=np.uint8, count=buffer.size,
                             offset=buffer.offset).reshape(count, buffer.size // count)

    def users(self, buffer: int) -> int:
        return sum(1 for g in self.root.subgraphs for t in g.tensors if t.buffer == buffer)

    # ---- editing -----------------------------------------------------------

    def keep_rows(self, graph, tensor: int, keep) -> int:
        """Cut a row-per-token weight (and its block scales) down to ``keep``.  Returns bytes saved."""
        import numpy as np

        saved = 0
        t = graph.tensors[tensor]
        targets = [tensor]
        details = t.quantization.details if t.quantization is not None else None
        if details is not None and getattr(details, "scales", -1) >= 0:
            targets.append(details.scales)
        for index in targets:
            target = graph.tensors[index]
            if self.users(target.buffer) != 1:
                raise ValueError(f"buffer {target.buffer} is shared; cutting it would change another tensor")
            rows = self.rows(graph, index)
            kept = np.ascontiguousarray(rows[keep])
            self.replaced[target.buffer] = kept.tobytes()
            saved += rows.size - kept.size
            shape = np.array(target.shape, dtype=np.int32)
            shape[0] = len(keep)
            target.shape = shape
            if target.shapeSignature is not None:
                signature = np.array(target.shapeSignature, dtype=np.int32)
                signature[0] = len(keep)
                target.shapeSignature = signature
        return saved

    def constant(self, graph, name: str, array) -> int:
        """A new constant tensor, stored inside the flatbuffer (they are 1 MB)."""
        import numpy as np

        S = self.schema
        types = {np.dtype(np.int32): S.TensorType.INT32, np.dtype(np.float32): S.TensorType.FLOAT32}
        buffer = S.BufferT()
        buffer.data = np.frombuffer(array.tobytes(), dtype=np.uint8)
        self.root.buffers.append(buffer)
        return self._tensor(graph, name, array.shape, types[array.dtype], len(self.root.buffers) - 1)

    def variable(self, graph, name: str, shape, like: int) -> int:
        """A new intermediate tensor with the element type of tensor ``like``."""
        return self._tensor(graph, name, shape, graph.tensors[like].type, 0)

    def _tensor(self, graph, name: str, shape, kind: int, buffer: int) -> int:
        import numpy as np

        tensor = self.schema.TensorT()
        tensor.name = name.encode()
        tensor.shape = np.array(shape, dtype=np.int32)
        tensor.type = kind
        tensor.buffer = buffer
        tensor.hasRank = True
        graph.tensors.append(tensor)
        return len(graph.tensors) - 1

    def opcode(self, builtin: int, version: int = 1) -> int:
        for index, code in enumerate(self.root.operatorCodes):
            if code.builtinCode == builtin and code.version == version and code.customCode is None:
                return index
        code = self.schema.OperatorCodeT()
        code.builtinCode = builtin
        code.deprecatedBuiltinCode = min(builtin, 127)
        code.version = version
        self.root.operatorCodes.append(code)
        return len(self.root.operatorCodes) - 1

    def operator(self, graph, position: int, builtin: int, inputs: list[int], outputs: list[int],
                 options_type: int = 0, options=None) -> None:
        import numpy as np

        op = self.schema.OperatorT()
        op.opcodeIndex = self.opcode(builtin)
        op.inputs = np.array(inputs, dtype=np.int32)
        op.outputs = np.array(outputs, dtype=np.int32)
        op.builtinOptionsType = options_type
        op.builtinOptions = options
        graph.operators.insert(position, op)

    def find(self, graph, builtin: int, weight_rows: int) -> int:
        """The one operator of this kind whose second input has ``weight_rows`` rows."""
        hits = []
        for index, op in enumerate(graph.operators):
            code = self.root.operatorCodes[op.opcodeIndex]
            if max(code.builtinCode, code.deprecatedBuiltinCode) != builtin or len(op.inputs) < 2:
                continue
            shape = graph.tensors[op.inputs[1]].shape
            if shape is not None and len(shape) == 2 and int(shape[0]) == weight_rows:
                hits.append(index)
        if len(hits) != 1:
            raise ValueError(f"{self.path.name}: expected one operator {builtin} over a "
                             f"{weight_rows}-row weight, found {len(hits)}")
        return hits[0]

    # ---- writing -----------------------------------------------------------

    def _pack(self) -> bytes:
        import flatbuffers

        buffer_type = self.schema.BufferT
        generated, buffer_type.Pack = buffer_type.Pack, _pack_buffer
        try:
            builder = flatbuffers.Builder(1 << 20)
            builder.Finish(self.root.Pack(builder), file_identifier=b"TFL3")
            return bytes(builder.Output())
        finally:
            buffer_type.Pack = generated

    def save(self, out: Path) -> int:
        """Write the edited model; untouched weights are copied from the source file."""
        external = [(index, buffer) for index, buffer in enumerate(self.root.buffers)
                    if buffer.offset > _EXTERNAL]
        sources = []
        for index, buffer in external:
            sources.append((buffer.offset, buffer.size))
            if index in self.replaced:
                buffer.size = len(self.replaced[index])
        # Offsets are fixed-width fields, so the graph's packed size does not
        # depend on their values: pack once to learn it, then once for real.
        graph_bytes = len(self._pack())
        cursor = -(-graph_bytes // _ALIGN) * _ALIGN
        for _index, buffer in external:
            buffer.offset = cursor
            cursor = -(-(cursor + buffer.size) // _ALIGN) * _ALIGN
        packed = self._pack()
        if len(packed) != graph_bytes:
            raise RuntimeError("the graph changed size between the two packs")
        with open(out, "wb") as target:
            target.write(packed)
            for (index, buffer), (offset, size) in zip(external, sources):
                target.write(b"\0" * (buffer.offset - target.tell()))
                if index in self.replaced:
                    target.write(self.replaced[index])
                    continue
                for start in range(offset, offset + size, 1 << 26):
                    target.write(self._map[start:min(start + (1 << 26), offset + size)])
            return target.tell()


def _row_of(keep, vocab: int, fallback: int):
    """``row_of[id]``: the row a token id now sits in, ``fallback``'s row if dropped."""
    import numpy as np

    keep = np.asarray(keep, dtype=np.int64)
    position = np.searchsorted(keep, fallback)
    if position >= len(keep) or keep[position] != fallback:
        raise ValueError(f"the fallback token {fallback} must be kept")
    row_of = np.full(vocab, position, dtype=np.int32)
    row_of[keep] = np.arange(len(keep), dtype=np.int32)
    return row_of


def trim_lookup(src: Path, dst: Path, keep, vocab: int, fallback: int) -> dict:
    """Cut the table of an embedder section (token or per-layer embeddings)."""
    import numpy as np

    model = Model(src)
    S = model.schema
    try:
        (signature,) = model.signatures()
        graph = model.graph(signature)
        position = model.find(graph, S.BuiltinOperator.EMBEDDING_LOOKUP, vocab)
        lookup = graph.operators[position]
        ids, table = int(lookup.inputs[0]), int(lookup.inputs[1])
        saved = model.keep_rows(graph, table, keep)
        row_of = model.constant(graph, "trim.row_of", _row_of(keep, vocab, fallback))
        rows = model.variable(graph, "trim.rows", graph.tensors[ids].shape, ids)
        options = S.GatherOptionsT()
        options.axis = 0
        model.operator(graph, position, S.BuiltinOperator.GATHER, [row_of, ids], [rows],
                       S.BuiltinOptions.GatherOptions, options)
        lookup.inputs = np.array([rows] + [int(i) for i in lookup.inputs[1:]], dtype=np.int32)
        size = model.save(dst)
    finally:
        model.close()
    return {"section": signature, "bytes": size, "saved": saved}


def trim_output_layer(src: Path, dst: Path, keep, vocab: int, signature: str = "decode") -> dict:
    """Cut ``lm_head`` in the decoder and spread its logits back over all ids."""
    import numpy as np

    model = Model(src)
    S = model.schema
    try:
        graph = model.graph(signature)
        position = model.find(graph, S.BuiltinOperator.FULLY_CONNECTED, vocab)
        head = graph.operators[position]
        logits = int(head.outputs[0])
        shape = [int(d) for d in graph.tensors[logits].shape]
        if shape[-1] != vocab:
            raise ValueError(f"the output layer writes {shape}, expected a last dimension of {vocab}")
        saved = model.keep_rows(graph, int(head.inputs[1]), keep)
        kept_logits = model.variable(graph, "trim.kept_logits", shape[:-1] + [len(keep)], logits)
        spread = model.variable(graph, "trim.spread_logits", shape, logits)
        keep_array = np.asarray(keep, dtype=np.int64)
        row_of = np.zeros(vocab, dtype=np.int32)
        row_of[keep_array] = np.arange(len(keep_array), dtype=np.int32)
        mask = np.full(vocab, DROPPED_LOGIT, dtype=np.float32)
        mask[keep_array] = 0.0
        row_of_t = model.constant(graph, "trim.row_of", row_of)
        mask_t = model.constant(graph, "trim.mask", mask)
        head.outputs = np.array([kept_logits], dtype=np.int32)
        gather = S.GatherOptionsT()
        gather.axis = len(shape) - 1
        model.operator(graph, position + 1, S.BuiltinOperator.GATHER, [kept_logits, row_of_t],
                       [spread], S.BuiltinOptions.GatherOptions, gather)
        model.operator(graph, position + 2, S.BuiltinOperator.ADD, [spread, mask_t], [logits],
                       S.BuiltinOptions.AddOptions, S.AddOptionsT())
        size = model.save(dst)
    finally:
        model.close()
    return {"section": signature, "bytes": size, "saved": saved}


def copy_unchanged(src: Path, dst: Path) -> int:
    """Unpack and pack a section without editing it: the round-trip check."""
    model = Model(src)
    try:
        return model.save(dst)
    finally:
        model.close()
