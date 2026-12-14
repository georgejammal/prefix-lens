"""Asynchronous J++ top-ten unions for a single causal generation stream."""

import itertools
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import torch
from capture_prefix import DEPTHS
from depth_common import BANK, PAPER, make_decoder
from evidence import library
from fit_mixtures import normalize
from huggingface_hub import hf_hub_download
from prefix_recipes import PrefixRecipes
from prepare import DATA
from sweep_profiles import NEAR_FAMILIES
from workspace_lens.utils import load_lens_file


# Overlap the earlier residual-state search with generation using cached features and a
# separate readout worker. Its timing protocol differs from the KV runs.


def top_ten(scores):
    """Break ties by ascending vocabulary ID, including ties at the shortlist boundary."""
    values, ids = scores.topk(32, sorted=True)
    by_id = ids.argsort(dim=1)
    ordered = values.gather(1, by_id).argsort(dim=1, descending=True, stable=True)
    result = ids.gather(1, by_id).gather(1, ordered[:, :10])
    overflow = values[:, 9] == values[:, -1]
    if overflow.any():
        # Only the boundary ties need resolving. Top-k over int32 vocabulary IDs
        # gives the smallest tied IDs without sorting the entire vocabulary.
        rows = scores[overflow]
        threshold = values[overflow, 9:10]
        tied_ids = torch.arange(scores.size(1), device=scores.device, dtype=torch.int32)
        tied_ids = torch.where(rows == threshold, tied_ids, scores.size(1))
        smallest = tied_ids.topk(10, largest=False, sorted=True).values.long()
        old = result[overflow]
        n_higher = (values[overflow, :10] > threshold).sum(1, keepdim=True)
        slots = torch.arange(10, device=scores.device) - n_higher
        result[overflow] = torch.where(
            slots < 0, old, smallest.gather(1, slots.clamp_min(0))
        )
    return result


class Weights:
    def __init__(self, worker_device, model=None):
        self.device = torch.device("cuda", worker_device)
        self.staged_sources = set()
        with torch.cuda.device(self.device):
            if model is None:
                self.decode, spec = make_decoder()
            else:
                spec = json.loads((BANK / "decoder.json").read_text())
                # Copy resident checkpoint weights once, using a host staging
                # copy to work on PCIe systems regardless of peer support.
                head = model._lm_head.weight.detach()
                if head.device != self.device:
                    head = head.cpu().to(self.device)
                source = model._final_norm
                norm = type(source)(head.shape[-1], eps=spec["eps"]).to(
                    device=self.device, dtype=head.dtype
                )
                norm.load_state_dict(
                    {k: v.detach().cpu() for k, v in source.state_dict().items()}
                )
                norm.eval().requires_grad_(False)

                def decoder(x):
                    return torch.nn.functional.linear(norm(x.to(head.dtype)), head)

                self.decode = decoder
            self.excluded = torch.tensor(spec["excluded"], device=self.device)
            path = os.environ.get("LIVE_LENS_FILE") or hf_hub_download(
                "koayon/jpp-lenses",
                "qwen3.6-27b/lens.pt",
                revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
                local_files_only=True,
            )
            lens = load_lens_file(path, hf_model_name="Qwen/Qwen3.6-27B")
            remaining = [l for l in range(63) if l not in PAPER and l not in DEPTHS]
            self.groups = (PAPER, DEPTHS, remaining)
            self.jac = [
                torch.stack([lens.jacobians_L_dict_FN[l] for l in group]).to(
                    self.device
                )
                for group in self.groups
            ]
            self.order = torch.tensor(
                [l for group in self.groups for l in group], device=self.device
            ).argsort()
            self.center = torch.load(
                DATA / "fit-center.pt", weights_only=True, map_location=self.device
            )
            self.near_recipes = {
                name: (
                    torch.as_tensor(i, device=self.device),
                    torch.as_tensor(w, device=self.device),
                )
                for name, (i, w) in library("row4").items()
            }
            self.vocab = self.decode(self.center[:1, 0]).size(-1)
            torch.cuda.synchronize(self.device)


class ReadoutState:
    """Owned by a single worker thread and reset at each new prompt."""

    def __init__(self, weights, mode, uid, chunk=256):
        self.weights, self.mode, self.uid, self.chunk = weights, mode, uid, chunk
        self.near = self.history = self.prefix_hits = None
        self.length = 0
        self.recipes = PrefixRecipes(uid, weights.device) if mode == "mixed" else None

    def append_prefix(self, raw):
        end = self.length + raw.size(1)
        if self.history is None or end > self.history.size(2):
            capacity = max(8, 1 << (end - 1).bit_length())
            bank = raw.new_empty((3, raw.size(0), capacity, raw.size(2)))
            if self.history is not None:
                bank[:, :, : self.length].copy_(self.history[:, :, : self.length])
            self.history = bank
        current = self.history[:, :, self.length : end]
        current[0].copy_(raw)
        current[1].copy_(normalize(raw))
        current[2].copy_(normalize(raw - self.weights.center[DEPTHS, 0][:, None]))

    @property
    def far(self):
        return self.history[0, :, : self.length]

    def collect(self, states, group, width):
        # Layers run consecutively on each generation GPU. Pack each shard into
        # one transfer. All source references survive until the worker finishes.
        pieces = []
        for _, group_ids in itertools.groupby(group, key=lambda l: states[l].device):
            blocks = [states[l][0, -width:] for l in group_ids]
            packed = torch.stack(blocks)
            if packed.device.index in self.weights.staged_sources:
                packed = packed.cpu()
            pieces.append(packed.to(self.weights.device, non_blocking=True))
        return torch.cat(pieces) if len(pieces) > 1 else pieces[0]

    def advance(self, states):
        w = self.weights
        sample = next(iter(states.values()))
        if sample.ndim != 3 or sample.size(0) != 1:
            raise ValueError("readouts require one unpadded request per stream")
        size = sample.shape[1]
        full_prefix = self.mode == "mixed"
        needs_near = full_prefix or self.mode == "row4"
        current = []
        for i, group in enumerate(w.groups):
            if self.mode == "seven" and i != 0:
                continue
            width = min(size, 5) if needs_near else 1
            if full_prefix and i == 1:
                width = size
            x = self.collect(states, group, width)
            h = torch.bmm(x.float(), w.jac[i].transpose(1, 2))
            current.append(h[:, -5:] if needs_near else h[:, -1:])
            if full_prefix and i == 1:
                self.append_prefix(h)
        h = torch.cat(current) if len(current) > 1 else current[0]
        if self.mode != "seven":
            h = h.index_select(0, w.order)
        self.near = h if self.near is None else torch.cat([self.near, h], dim=1)[:, -5:]
        self.length += size

    def emit(self, buffer, vectors):
        # The output is the exact union of individual top tens; no candidate pruning.
        for v in vectors.reshape(-1, vectors.size(-1)).split(self.chunk):
            if not len(v):
                continue
            scores = self.weights.decode(v)
            scores.index_fill_(-1, self.weights.excluded, -torch.inf)
            buffer.index_fill_(0, top_ten(scores).reshape(-1), True)

    def near_views(self):
        w = self.weights
        ix = [max(0, self.near.size(1) - 1 - i) for i in (0, 1, 2, 4)]
        z = self.near[:, ix].flatten(0, 1)
        center = z - w.center.flatten(0, 1)
        profile = "row5" if self.mode == "mixed" else "row4"
        for name in NEAR_FAMILIES[profile]:
            slots, weights = w.near_recipes[name]
            vectors = center if name in ("center4", "contrast4") else z
            yield (vectors[slots] * weights[:, :, None]).sum(1)

    def evaluate(self, states, *, rebuild_prefix=False):
        prev = self.length
        self.advance(states)
        w = self.weights
        hits = torch.zeros(w.vocab, device=w.device, dtype=torch.bool)
        if self.mode in ("seven", "all"):
            self.emit(hits, self.near[:, -1])
        if self.mode == "mixed":
            if self.prefix_hits is None or rebuild_prefix:
                self.prefix_hits = torch.zeros_like(hits)
                prev = 0
            # When one token arrives the previous endpoint becomes an earlier
            # position. Its raw/centered and the new adjacent change are the only
            # newly eligible unmixed prefix readouts.
            first = max(0, prev - 1)
            z = self.far
            earlier = z[:, first:-1]
            centered = self.history[2, :, : self.length]
            self.emit(self.prefix_hits, earlier)
            self.emit(self.prefix_hits, centered[:, first:-1])
            normalized = self.history[1, :, : self.length]
            self.emit(
                self.prefix_hits,
                normalized[:, first + 1 :] - 0.65 * normalized[:, first:-1],
            )
            hits.copy_(self.prefix_hits)
            recipes = self.recipes.for_length(self.length)
            for k, (layer, token, weight) in recipes.items():
                self.emit(hits, (normalized[layer, token] * weight[:, :, None]).sum(1))
                if k == 4:
                    self.emit(
                        hits, (centered[layer, token] * weight[:, :, None]).sum(1)
                    )
        if self.mode in ("row4", "mixed"):
            for vectors in self.near_views():
                self.emit(hits, vectors)
        return hits.nonzero().flatten().int().cpu()


class LiveReadout:
    """Attach for one request; submit each observed forward and drain on close.

    The generation thread retains only tensor references and records one ready
    event per source GPU. A bounded FIFO provides backpressure without dropping
    tokens. Each future returns (CPU top-ten union IDs, completion timestamp).
    """

    def __init__(self, model, weights, mode, uid, pending=3):
        if mode not in ("seven", "all", "row4", "mixed") or pending < 1:
            raise ValueError("invalid mode or queue depth")
        self.layers = model.layers
        self.indices = list(PAPER if mode == "seven" else range(63))
        self.state = ReadoutState(weights, mode, uid)
        self.limit = pending
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()
        self.handles = []
        self.frame = {}
        self.streams = {}

    def __enter__(self):
        try:
            for layer in self.indices:

                def capture(module, args, out, l=layer):
                    self.frame[l] = out if torch.is_tensor(out) else out[0]

                self.handles.append(self.layers[layer].register_forward_hook(capture))
        except BaseException:
            self.stop_capture()
            self.executor.shutdown(wait=True)
            raise
        return self

    def submit(self):
        frame, self.frame = self.frame, {}
        if len(frame) != len(self.indices):
            raise RuntimeError("incomplete forward")
        if len(self.pending) >= self.limit:
            self.pending.popleft().result()
        events = {}
        for device in {x.device for x in frame.values()}:
            events[device] = torch.cuda.current_stream(device).record_event()
        future = self.executor.submit(self._consume, frame, events)
        self.pending.append(future)
        return future

    @torch.inference_mode()
    def _consume(self, frame, events):
        worker = self.state.weights.device
        with ExitStack() as stack:
            for device in sorted(set(events) | {worker}, key=lambda d: d.index):
                if device not in self.streams:
                    self.streams[device] = torch.cuda.Stream(device=device)
                stream = self.streams[device]
                stack.enter_context(torch.cuda.stream(stream))
                if device in events:
                    stream.wait_event(events[device])
            with torch.cuda.device(worker):
                ids = self.state.evaluate(frame)
        return ids, time.perf_counter()

    def stop_capture(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.frame = {}

    def __exit__(self, *exc):
        self.stop_capture()
        self.executor.shutdown(wait=True)
        if not exc[0]:
            for f in self.pending:
                f.result()


@contextmanager
def observe_generation(
    model, weights, mode, uid, on_submit, *, prompt_only=False, pending=3
):
    """Observe ordinary model.generate() or cached single-request forwards.

    Use 'row4' for nearby positions or 'mixed' for the pruned full-prefix row 5.

    on_submit receives a Future for each frame, in generation order. The
    callback should return immediately. The context drains submitted frames
    and releases hooks even if generation raises.
    """
    with LiveReadout(model, weights, mode, uid, pending=pending) as live:

        def after_last_source(module, args, output):
            on_submit(live.submit())
            if prompt_only:
                live.stop_capture()
                hook.remove()

        # All requested activations exist before the remaining transformer
        # blocks and Qwen's own vocabulary head execute.
        hook = live.layers[live.indices[-1]].register_forward_hook(after_last_source)
        try:
            yield live
        finally:
            hook.remove()
