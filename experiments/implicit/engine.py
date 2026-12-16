"""One frozen reader and the corresponding all-layer J++ comparator.
The reader does not see the gold labels. No forward pass decodes a generated explanation.
"""

from pathlib import Path
from contextlib import ExitStack
import hashlib, json, os
import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
from jlens import from_hf
from workspace_lens.utils import load_lens_file
from lens_evals.eval_utils import (
    candidate_token_ids,
    all_non_semantic_token_ids,
    ORDER_OPS_SYNONYMS,
    formatting_token_ids_of,
)
from versions.residual_binding.reader import capture, rms, transfer, ResidualBinding
from prefix_lens import load, MODELS, staged_dispatch as staged_dispatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = HERE / "srcdata"
OUT = ROOT / "results" / HERE.name
if os.environ.get("IP_OUT"):
    OUT = Path(os.environ["IP_OUT"])
GEMMA_READY = Path(os.environ.get("IP_GEMMA_READY", "gemma-ready.json"))
GEMMA = "google/gemma-4-31B"


def read(p):
    return json.loads(Path(p).read_text())


def save(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_gemma():
    # The published 31B checkpoint is multimodal. Only its text decoder is used.
    from transformers import Gemma4ForConditionalGeneration

    cfg = read(GEMMA_READY)
    assert cfg["revision"] == "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89"
    assert "237dab6ea0e611d964bf407f13ba1655f1a6ae43" in cfg["lens"]
    p = "model.language_model."
    mapping = {
        "model.vision_tower": 1,
        "model.embed_vision": 1,
        p + "embed_tokens": 0,
        p + "rotary_emb": 0,
        p + "norm": 0,
        "lm_head": 0,
    }
    if torch.cuda.device_count() == 3:
        mapping.update(
            {p + f"layers.{j}": sum(j >= k for k in [15, 38]) for j in range(60)}
        )
        mapping["model.vision_tower"] = 2
        mapping["model.embed_vision"] = 2
    elif torch.cuda.device_count() == 4:
        mapping.update(
            {p + f"layers.{j}": sum(j >= k for k in [9, 26, 43]) for j in range(60)}
        )
        mapping["model.vision_tower"] = 3
        mapping["model.embed_vision"] = 3
    else:
        mapping.update({p + f"layers.{j}": int(j >= 26) for j in range(60)})
    print("Gemma checkpoint", cfg["revision"], flush=True)
    hf = Gemma4ForConditionalGeneration.from_pretrained(
        cfg["model"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=mapping,
        local_files_only=True,
    ).eval()
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    m = from_hf(hf, tokenizer=tok)
    print("TEXT ready", m, flush=True)
    lens = load_lens_file(cfg["lens"], hf_model_name=GEMMA)
    maps = {
        int(j): w.to(m._lm_head.weight.device, torch.float32)
        for j, w in lens.jacobians_L_dict_FN.items()
    }
    assert sorted(maps) == list(range(59)), sorted(maps)
    return m, maps


def decompose(block, qkv, raw, gate, length):
    """Return earlier writes and individual per-position contributions to each head.
    Sum all tokens, including self, to verify agreement with the native attention output.
    """
    q, k, v = qkv
    a = block.self_attn
    window = getattr(a, "sliding_window", None)
    assert k.shape[1] == v.shape[1] == length and (not window or length <= window)
    H, _, D = q.shape
    k, v = [x.repeat_interleave(a.num_key_value_groups, 0) for x in [k, v]]
    assert k.shape == v.shape == (H, length, D)
    att = (q.float() @ k.float().transpose(-2, -1) * a.scaling).softmax(-1)
    val = v.float()
    if gate is not None:
        val = val * gate[:, None].float()
    W = a.o_proj.weight.view(-1, H, D)
    full, past = torch.einsum(
        "bhd,nhd->bhn",
        torch.cat((att @ val, att[:, :, :-1] @ val[:, :-1]), 1)
        .transpose(0, 1)
        .to(W.dtype),
        W,
    ).float()
    cosine = torch.nn.functional.cosine_similarity(full.sum(0), raw.float(), dim=0)
    factor = None
    if gate is None:
        norm = block.post_attention_layernorm
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
        assert eps is not None
        factor = norm.weight.float() * (raw.float().square().mean() + eps).rsqrt()
        if hasattr(block, "layer_scalar"):
            factor = factor * block.layer_scalar.float()
        past = past * factor
    return past, cosine, (att.squeeze(1), val, W, factor)


def tok_forms(tok, label, math=False):
    return sorted(
        set(candidate_token_ids(tok, str(label), expand_order_ops_synonyms=math))
    )


def scores(logits, groups):
    """Each column has an accepted set of single-token surface forms. Strictly higher wins."""
    assert all(groups)
    out = []
    for ids in groups:
        best = logits[:, ids].amax(dim=1)
        out.append(1 + (logits > best[:, None]).sum(dim=1, dtype=torch.int32))
    return torch.stack(out, 1)


class Engine:
    def __init__(self, kind, training=False):
        torch.set_float32_matmul_precision("highest")
        self.kind = kind
        self.dest = OUT / kind
        self.dest.mkdir(parents=True, exist_ok=True)
        print(
            "START",
            kind,
            torch.cuda.device_count(),
            torch.cuda.get_device_name(),
            flush=True,
        )
        if kind == "gemma":
            self.m, self.maps = load_gemma()
            if not training:
                self.order = read(self.dest / "heads.json")[: len(self.maps)]
                self.binding = ResidualBinding(self.m.d_model).to(
                    self.m._lm_head.weight.device
                )
                self.binding.load_state_dict(
                    load_file(str(self.dest / "reader.safetensors"))
                )
                self.binding.eval().requires_grad_(False)
        else:
            f = load(kind)
            self.binding = f.binding
            self.m, self.maps, self.order = (
                f.features.model,
                f.features.maps,
                f.features.order,
            )
            self.m.tokenizer = AutoTokenizer.from_pretrained(
                MODELS[kind][0], revision=MODELS[kind][1]
            )
            if kind == "olmo" and hasattr(self.m.tokenizer, "add_bos_token"):
                self.m.tokenizer.add_bos_token = True
        self.tok = self.m.tokenizer
        self.device = self.m._lm_head.weight.device
        self.n = len(self.maps)
        assert self.n == self.m.n_layers - 1
        if kind == "gemma":
            excluded = all_non_semantic_token_ids(
                self.tok, self.m._lm_head.weight.size(0)
            )
            spare = {
                t for w in ORDER_OPS_SYNONYMS for t in tok_forms(self.tok, w, True)
            }
            mask = {"general": sorted(excluded), "arithmetic": sorted(excluded - spare)}
        else:
            mask = read(HERE / "frozen" / "benchmark" / kind / "masks.json")
        self.exclude = set(mask["general"])
        self.masks = {
            k: torch.tensor(v, dtype=torch.long, device=self.device)
            for k, v in mask.items()
        }
        self.format = torch.tensor(
            formatting_token_ids_of(self.tok, self.m._lm_head.weight.size(0)),
            device=self.device,
        )
        if not training:
            self.configure(self.order)
        print(
            "READY",
            self.n,
            "maps",
            len(self.exclude),
            "excluded",
            self.masks.keys(),
            flush=True,
        )

    def configure(self, order):
        self.order = [tuple(p) for p in order]
        self.groups = {}
        for i, (j, h) in enumerate(self.order):
            self.groups.setdefault(j, []).append((i, h))
        self.which = torch.tensor([j for j, h in self.order], device=self.device)
        assert len(set(self.order)) == len(self.order)

    def encode(self, text):
        ids = self.tok(text, add_special_tokens=True).input_ids
        assert 1 < len(ids) <= 512
        return ids

    @torch.no_grad()
    def extract(self, ids, retain=False, select=False):
        assert 1 < len(ids) <= 512
        acts = {}
        r = {}

        def remember(j):
            def cb(mod, ins):
                r[j] = ins[0][0, -1]

            return cb

        def record(j):
            def hook(mod, inputs, out):
                t = out if torch.is_tensor(out) else out[0]
                acts[j] = t[0] if retain else t[0, -1]

            return hook

        with ExitStack() as stack:
            for j, layer in enumerate(self.m.layers):
                stack.callback(layer.register_forward_hook(record(j)).remove)
                if select and j in self.groups:
                    stack.callback(
                        layer.pre_feedforward_layernorm.register_forward_pre_hook(
                            remember(j)
                        ).remove
                    )
            states, qkv, gates, raw = stack.enter_context(capture(self.m, self.groups))
            self.m.forward(torch.tensor([ids], device=self.m.input_device))
        self.acts = acts if retain else None
        state = torch.stack(
            [
                transfer(acts[j][-1] if retain else acts[j], self.device)
                for j in range(self.n + 1)
            ]
        ).float()
        assert state.shape == (self.n + 1, self.m.d_model)
        J = torch.cat([state[j : j + 1] @ self.maps[j].T for j in range(self.n)])
        c = J.new_empty((len(self.order), self.m.d_model))
        cos = []
        self.contrib = {}
        for j, picks in self.groups.items():
            past, test, trace = decompose(
                self.m.layers[j], qkv[j], raw[j], gates.get(j), len(ids)
            )
            cos.append(transfer(test, self.device))
            slots, heads = zip(*picks)
            if select:
                # Only for ranking candidate heads on the Gemma development prompts.
                # The final reader uses the attention write alone.
                layer = self.m.layers[j]
                s = layer.layer_scalar.float()
                x = torch.cat(
                    [r[j][None].float(), r[j][None].float() - past / s], 0
                ).to(r[j].dtype)
                y = layer.post_feedforward_layernorm(
                    layer.mlp(layer.pre_feedforward_layernorm(x))
                ).float()
                past = past + s * (y[:1] - y[1:])
            c[list(slots)] = rms(
                transfer(past[list(heads)], self.device) @ self.maps[j].T
            )
            if retain:
                self.contrib[j] = trace
        self.cos = float(torch.stack(cos).min())
        assert self.cos > 0.98, self.cos
        return J, rms(J[self.which]), c, state[-1]

    def decode(self, z, math=False):
        logits = self.m.unembed(z)
        logits.index_fill_(
            1, self.masks["arithmetic" if math else "general"], -torch.inf
        )
        return logits

    @torch.no_grad()
    def readout(self, ids, math=False, retain=False):
        J, h, c, last = self.extract(ids, retain)
        z = self.binding(h, c)
        if retain:
            self.h, self.c = h, c
        assert J.size() == z.size() and torch.isfinite(z).all()
        return self.decode(torch.cat([J, z]), math).chunk(2), last
