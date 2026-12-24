"""Muse Glimmer forward pass in numpy: our transcription of llama.cpp 3cf03257's graph (src/models/muse-glimmer.cpp,
llama-graph.cpp build_norm / build_qkv / build_attn_mha / build_ffn, ggml-cpu rms_norm / rope / soft_max), kept to
the same numerics: F32 weights run as plain f32 matmuls (no activation rounding); Q4_K weights run through
q8k_quant first, because llama.cpp's CPU repack path quantises the activations to Q8_K for them (that quantisation
is the backend's real numeric path, not slack - see q8k_quant); matmuls, softmax and the head accumulate
in float64 and round to f32; rms_norm follows ggml-cpu's op order; RoPE replicates ggml_rope_cache_init's
incremental f32 theta (theta starts at the position, multiplied by powf(freq_base, -2/n_rot) each pair) and
rotate_pairs' consecutive-pair rotation for GGML_ROPE_TYPE_NORMAL.

Every seam llama.cpp's graph names is returned by the same name (see goldens.PAIRS), plus "logits" = the
softcapped output. The attention mask is causal for all layers and, on the local (is_swa) layers, also the
sliding window (llama_hparams::is_masked_swa: masked when p1 - p0 >= n_swa); the global layer runs NoPE.
"""
from __future__ import annotations

import numpy as np

from . import gguf

F32 = np.float32


def rms_norm(x, w, eps):
    """ggml_rms_norm (+ ggml_mul) in ggml-cpu's order: double sum of f32 squares, f32 mean and scale,
    f32 (x * scale) * w."""
    x = np.asarray(x, dtype=F32)
    mean = ((x * x).astype(np.float64).sum(-1, keepdims=True) / x.shape[-1]).astype(F32)
    y = x * (F32(1.0) / np.sqrt(mean + F32(eps)))
    return y * np.asarray(w, dtype=F32) if w is not None else y


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))).astype(np.float32)


def silu(x):
    x = np.asarray(x, dtype=np.float64)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def q8k_quant(x):
    """x (..., in) -> the activations as llama.cpp's CPU repack path sees them for Q4_K weights, dequantised:
    per row, per 256 super-block (QK_K), amax and the signed value achieving it -> iscale = -127/max (0 when
    the block is all zero), qs = nearest_int(x*iscale) - round-half-even, ggml-quants.c:621's magic-number
    form - d = 1/iscale; return qs*d, f32. Source: repack.cpp's ggml_quantize_mat_q8_K_4x*/_generic (the
    GEMM path) and ggml-quants.c's quantize_row_q8_K_ref (the GEMV path) - one convention, iscale = -127/max.
    The backend's integer dot runs on qs and multiplies the scales per block, so qs*d - not x - is what the
    backend really multiplies the weights by. Verified on the real goldens (GL0.1b): rebuilding logits_head
    from the golden's own result_norm lands at rel 8.5e-07 with this quantisation vs 1.0e-02 without
    (scratch/exp-q8k.py)."""
    X = np.asarray(x, dtype=F32)
    K = X.shape[-1]
    assert K % 256 == 0, "llama.cpp's q8_K quantiser asserts k % QK_K == 0"
    Xb = X.reshape(-1, K // 256, 256)
    ax = np.abs(Xb)
    amax = ax.max(axis=2)
    idx = ax.argmax(axis=2)                       # the C loop keeps the first strict maximum
    maxs = np.take_along_axis(Xb, idx[:, :, None], 2)[:, :, 0]
    safe = np.where(amax > 0, maxs, F32(1.0)).astype(F32)
    iscale = np.where(amax > 0, F32(-127.0) / safe, F32(0.0)).astype(F32)
    qs = np.rint(Xb * iscale[:, :, None]).astype(F32)
    nz = iscale != 0
    d = np.where(nz, F32(1.0) / np.where(nz, iscale, F32(1.0)), F32(0.0)).astype(F32)
    return (qs * d[:, :, None]).reshape(X.shape)


class Model:
    def __init__(self, path):
        self.r = gguf.Reader(path)
        r = self.r
        a = "muse-glimmer"
        self.p = {
            "dim": r.value(f"{a}.embedding_length"),
            "vocab": r.value(f"{a}.vocab_size", len(r.value("tokenizer.ggml.tokens", []))),
            "n_layer": r.value(f"{a}.block_count"),
            "heads": r.value(f"{a}.attention.head_count"),
            "kv_heads": r.value(f"{a}.attention.head_count_kv", r.value(f"{a}.attention.head_count")),
            "head_dim": r.value(f"{a}.attention.key_length"),
            "eps": r.value(f"{a}.attention.layer_norm_rms_epsilon"),
            "post_eps": 1e-8,                      # muse-glimmer.cpp's fixed post_norm_eps
            "freq_base": r.value(f"{a}.rope.freq_base"),
            "freq_base_swa": r.value(f"{a}.rope.freq_base_swa", r.value(f"{a}.rope.freq_base")),
            "rope_dim": r.value(f"{a}.rope.dimension_count", r.value(f"{a}.attention.key_length")),
            "window": r.value(f"{a}.attention.sliding_window"),
            "pattern": r.value(f"{a}.attention.sliding_window_pattern"),
            "softcap": r.value(f"{a}.final_logit_softcapping", 0.0),
            "logit_scale": r.value(f"{a}.logit_scale", 1.0),
        }
        assert self.p["rope_dim"] == self.p["head_dim"], "ref.py rotates the full head dim"
        self.W = {n: gguf.decode(t.type_name, r.raw(n), t.shape) for n, t in r.tensors.items()}

    def mm(self, name, x):
        """ggml_mul_mat(W, x) for x (..., in) -> (..., out), float64 accumulation rounded to f32. On Q4_K
        weights the activations go through q8k_quant first: llama.cpp's CPU repack path quantises them to
        Q8_K for those weights (tensor_traits<block_q4_K, .., GGML_TYPE_Q8_K>), so the quantisation is the
        backend's real numeric path, not slack to be averaged out; F32 weights run clean, as the backend does."""
        W = self.W[name]
        if self.r.tensors[name].type_name == "Q4_K":
            x = q8k_quant(x)
        return (np.asarray(x, np.float64) @ W.astype(np.float64).T).astype(np.float32)

    def rope(self, x, pos, base):
        """ggml_rope_ext, GGML_ROPE_TYPE_NORMAL: per position the cache walks theta = pos, theta *= theta_scale
        (f32), cos/sin of each; consecutive pairs (2i, 2i+1) rotate by (cos, sin). x (..., head_dim)."""
        n = self.p["rope_dim"]
        ts = F32(np.float32(base) ** np.float32(-2.0 / n))                 # powf(freq_base, -2/n_dims)
        out = np.array(x, dtype=F32, copy=True)
        for t, ppos in enumerate(pos):
            theta = F32(ppos)
            cos = np.empty(n // 2, F32)
            sin = np.empty(n // 2, F32)
            for i in range(n // 2):
                cos[i] = F32(np.cos(np.float64(theta)))
                sin[i] = F32(np.sin(np.float64(theta)))
                theta = F32(theta * ts)
            v0, v1 = out[t, ..., 0::2].copy(), out[t, ..., 1::2].copy()
            out[t, ..., 0::2] = v0 * cos - v1 * sin
            out[t, ..., 1::2] = v0 * sin + v1 * cos
        return out

    def attn(self, il, x, out):
        """muse-glimmer.cpp's attention block: QKV, gate from the pre-norm input, QK-norm, RoPE on the local
        layers, GQA causal attention (kq_scale = 1/sqrt(head_dim)), sigmoid gate between attn_out and o_proj."""
        p = self.p
        pre = f"blk.{il}."
        nh, nkv, hd = p["heads"], p["kv_heads"], p["head_dim"]
        T = x.shape[0]
        q = self.mm(pre + "attn_q.weight", x).reshape(T, nh, hd)
        k = self.mm(pre + "attn_k.weight", x).reshape(T, nkv, hd)
        v = self.mm(pre + "attn_v.weight", x).reshape(T, nkv, hd)
        gate = self.mm(pre + "attn_gate.weight", x)
        out[f"attn_gate_proj-{il}"] = gate
        q = rms_norm(q, self.W[pre + "attn_q_norm.weight"], p["eps"])
        k = rms_norm(k, self.W[pre + "attn_k_norm.weight"], p["eps"])
        out[f"Qcur_normed-{il}"] = q
        out[f"Kcur_normed-{il}"] = k
        local = bool(p["pattern"][il])
        if local:
            q = self.rope(q, np.arange(T), p["freq_base_swa"])   # get_rope_freq_base: is_swa -> freq_base_swa
            k = self.rope(k, np.arange(T), p["freq_base_swa"])
            out[f"Qcur_rope-{il}"] = q
            out[f"Kcur_rope-{il}"] = k
        g = nh // nkv
        kg, vg = k[:, np.arange(nh) // g], v[:, np.arange(nh) // g]
        att = np.einsum("thd,shd->ths", q.astype(np.float64), kg.astype(np.float64)) * F32(1.0 / np.sqrt(hd))
        idx = np.arange(T)
        ok = idx[None, :] <= idx[:, None]
        if local:
            ok &= (idx[:, None] - idx[None, :]) < p["window"]              # is_masked_swa: p1 - p0 >= n_swa
        att = np.where(ok[:, None, :], att, -np.inf)
        att = att - att.max(-1, keepdims=True)
        att = np.exp(att)
        att = att / att.sum(-1, keepdims=True)
        o = np.einsum("ths,shd->thd", att, vg.astype(np.float64)).astype(np.float32).reshape(T, nh * hd)
        out[f"attn_out-{il}"] = o
        gs = sigmoid(gate)
        out[f"attn_gate_sig-{il}"] = gs
        gated = (o * gs).astype(F32)
        out[f"attn_gated-{il}"] = gated
        y = self.mm(pre + "attn_output.weight", gated)
        out[f"attn_o_proj-{il}"] = y
        return y

    def forward(self, tokens) -> dict:
        p, out = self.p, {}
        eps = p["eps"]
        x = self.W["token_embd.weight"][np.asarray(tokens, dtype=np.int64)]
        out["embd"] = x
        x = rms_norm(x, None, eps)
        out["embd_norm"] = x
        for il in range(p["n_layer"]):
            pre = f"blk.{il}."
            xin = x
            cur = rms_norm(xin, self.W[pre + "attn_norm.weight"], eps)
            out[f"attn_norm-{il}"] = cur
            y = self.attn(il, cur, out)
            pa = rms_norm(y, None, p["post_eps"]) * self.W[pre + "post_attention_norm.weight"]
            out[f"attn_post_norm-{il}"] = pa
            ffn_inp = (pa + xin).astype(F32)
            out[f"ffn_inp-{il}"] = ffn_inp
            cur = rms_norm(ffn_inp, self.W[pre + "ffn_norm.weight"], eps)
            out[f"ffn_norm-{il}"] = cur
            up = self.mm(pre + "ffn_up.weight", cur)
            gt = self.mm(pre + "ffn_gate.weight", cur)
            act = (silu(gt) * up).astype(F32)
            y = self.mm(pre + "ffn_down.weight", act)
            out[f"ffn_out-{il}"] = y
            pf = rms_norm(y, None, p["post_eps"]) * self.W[pre + "post_ffw_norm.weight"]
            out[f"ffn_post_norm-{il}"] = pf
            x = (pf + ffn_inp).astype(F32)                                 # l_out = ffn_inp + post_ffn
            out[f"l_out-{il}"] = x
        h = rms_norm(x, self.W["output_norm.weight"], eps)
        out["result_norm"] = h
        lh = self.mm("output.weight", h)
        out["logits_head"] = lh
        ls = (lh * F32(p["logit_scale"])).astype(F32)
        out["logits_scaled"] = ls
        if p["softcap"] > 0:
            cap = F32(p["softcap"])
            t = np.tanh((ls * (F32(1.0) / cap)).astype(np.float64)).astype(F32)
            out["logits"] = (t * cap).astype(F32)
            out["result_output"] = out["logits"]
        else:
            out["logits"] = out["result_output"] = ls
        return out


class DFlashModel:
    """The DFlash-2 drafter's forward in numpy: our transcription of llama.cpp 3cf03257's src/models/dflash.cpp
    (the embd-injection and noise-block paths of graph<false>, build_dflash2_conv, build_dflash2_selector) and of
    common/speculative.cpp's dflash2 walk, kept to Model's numerics (f64 accumulation rounded once to f32, ggml-cpu's
    rms order, the incremental f32 rope theta).  The drafter has no embedding or head of its own: the trunk's
    token_embd and output weights are shared (llama.cpp shares them via ctx_other), and the taps are the trunk's
    residual stream at the target layers (muse-glimmer.cpp's t_layer_inp[il] = inpL).

    forward(toks, taps, anchor, mask_tok): the committed tokens are toks at positions 0..T-1 (taps (T, len(taps) *
    dim), the trunk's residual stream entering each target layer, in order); the noise block [anchor, mask *
    (block - 1)] sits at positions T .. T + block - 1.  Returns result_norm (block, dim), result_output (block,
    vocab - the drafter's own logit_scale / softcap keys applied, as llama.cpp reads them from the drafter's
    metadata), lattice (block, dim - the packed selector rows, row 0 the zero column the walk skips), proposals
    (block - 1,) and probs (block - 1,)."""

    def __init__(self, drafter_path, trunk_path):
        r = gguf.Reader(drafter_path)
        a = "dflash"
        self.p = {
            "dim": r.value(f"{a}.embedding_length"),
            "n_layer": r.value(f"{a}.block_count"),
            "heads": r.value(f"{a}.attention.head_count"),
            "kv_heads": r.value(f"{a}.attention.head_count_kv", r.value(f"{a}.attention.head_count")),
            "head_dim": r.value(f"{a}.attention.key_length"),
            "eps": r.value(f"{a}.attention.layer_norm_rms_epsilon"),
            "freq_base": r.value(f"{a}.rope.freq_base"),
            "window": r.value(f"{a}.attention.sliding_window"),
            "causal": bool(r.value(f"{a}.attention.causal", False)),
            "block": r.value(f"{a}.block_size"),
            "conv_kernel": r.value(f"{a}.conv_kernel_size"),
            "conv_group": r.value(f"{a}.conv_group_size"),
            "rank": r.value(f"{a}.selector_rank"),
            "top_k": r.value(f"{a}.selector_top_k"),
            "taps": list(r.value(f"{a}.target_layers")),
            "logit_scale": r.value(f"{a}.logit_scale", 0.0),
            "softcap": r.value(f"{a}.final_logit_softcapping", 0.0),
        }
        self.W = {n: gguf.decode(t.type_name, r.raw(n), t.shape) for n, t in r.tensors.items()}
        t = gguf.Reader(trunk_path)
        te = t.tensors["token_embd.weight"]
        self.embd = gguf.decode(te.type_name, t.raw("token_embd.weight"), te.shape)
        th = t.tensors["output.weight"]
        self.head = gguf.decode(th.type_name, t.raw("output.weight"), th.shape)

    def mm(self, name, x):
        W = self.W[name]
        return (np.asarray(x, np.float64) @ W.astype(np.float64).T).astype(np.float32)

    def rope(self, x, pos, base):
        """The drafter's rope is llama.cpp's LLM_ARCH_DFLASH type - NEOX (llama_model_rope_type: the legacy
        DFlash backbones are NeoX, the MUSE_GLIMMER trunk is the consecutive-pair NORM): the pairs of head
        values are offset by n_rot / 2, pair d rotating the elements d and d + n / 2.  The theta chain and
        the cos / sin are Model.rope's (ggml_rope_cache_init's incremental f32 theta, f64 trig rounded
        once)."""
        n = self.p["head_dim"]
        ts = F32(np.float32(base) ** np.float32(-2.0 / n))
        out = np.array(x, dtype=F32, copy=True)
        for t, ppos in enumerate(pos):
            theta = F32(ppos)
            cos = np.empty(n // 2, F32)
            sin = np.empty(n // 2, F32)
            for i in range(n // 2):
                cos[i] = F32(np.cos(np.float64(theta)))
                sin[i] = F32(np.sin(np.float64(theta)))
                theta = F32(theta * ts)
            v0, v1 = out[t, ..., :n // 2].copy(), out[t, ..., n // 2:].copy()
            out[t, ..., :n // 2] = v0 * cos - v1 * sin
            out[t, ..., n // 2:] = v0 * sin + v1 * cos
        return out

    def conv(self, x, dyn, base, side):
        """build_dflash2_conv, one side: out[r][c] = sum over the taps o with r - o >= 0 of
        (base[side][o][c] + dyn[r][side * kernel * groups + o * groups + c // group]) * x[r - o][c] - the
        f32 weight sum as ggml's, the products and the tap sum in f64 rounded once.  x (rows, H), dyn
        (rows, 2 * kernel * groups), base (2, kernel, H) numpy order."""
        p = self.p
        H, kernel, group = p["dim"], p["conv_kernel"], p["conv_group"]
        groups = H // group
        rows = x.shape[0]
        g = np.arange(H) // group
        out = np.empty((rows, H), F32)
        for r in range(rows):
            acc = np.zeros(H, np.float64)
            for o in range(kernel):
                if r - o < 0:
                    continue
                w = (base[side, o] + dyn[r, side * kernel * groups + o * groups + g]).astype(F32)
                acc += w.astype(np.float64) * x[r - o].astype(np.float64)
            out[r] = acc.astype(F32)
        return out

    def attn(self, q, kring, vring, kblk, vblk, s, slots, window):
        """The block's attention: row i sits at position s + i and sees the context ring's positions
        < s (window-masked: p1 - p0 >= n_swa is masked) and the block's own keys (every one when
        non-causal, j <= i when the GGUF says causal).  GQA query head h reads KV head h // (heads //
        kv_heads).  Model.attn's convention: f64 scores times the f32 scale, f64 softmax, f64 weighted
        sum rounded once.  q (rows, nh, hd) normed + rotated, kblk / vblk (rows, nkv, hd) the same."""
        p = self.p
        nh, nkv, hd = p["heads"], p["kv_heads"], p["head_dim"]
        gq = nh // nkv
        rows = q.shape[0]
        scale = F32(1.0 / np.sqrt(hd))
        kvh = np.arange(nh) // gq
        out = np.empty((rows, nh, hd), F32)
        for i in range(rows):
            pos_i = s + i
            lo = max(0, pos_i - window + 1)
            nctx = s - lo
            if nctx:
                idx = np.arange(lo, s) % slots
                kc = kring[idx][:, kvh]
                vc = vring[idx][:, kvh]
            else:
                kc = np.empty((0, nh, hd), F32)
                vc = np.empty((0, nh, hd), F32)
            k = np.concatenate([kc, kblk[:, kvh]], axis=0)
            v = np.concatenate([vc, vblk[:, kvh]], axis=0)
            att = np.einsum("hd,nhd->hn", q[i].astype(np.float64), k.astype(np.float64)) * scale
            nkeys = nctx + rows
            if p["causal"]:
                vis = np.ones(nkeys, bool)
                vis[nctx + i + 1:] = False
                att = np.where(vis[None, :], att, -np.inf)
            att = att - att.max(-1, keepdims=True)
            att = np.exp(att)
            att = att / att.sum(-1, keepdims=True)
            out[i] = np.einsum("hn,nhd->hd", att, v.astype(np.float64)).astype(F32)
        return out

    def forward(self, toks, taps, anchor, mask_tok) -> dict:
        p, out = self.p, {}
        eps = p["eps"]
        T = len(toks)
        B, nh, nkv, hd = p["block"], p["heads"], p["kv_heads"], p["head_dim"]
        slots = p["window"] + B
        s = T
        out["pos0"] = s

        # the context: fc -> enc norm -> per layer K (norm + rope) and V into the ring at pos % slots
        a = self.mm("fc.weight", taps)
        a = rms_norm(a, self.W["enc.output_norm.weight"], eps)
        out["inp_g_embeddings"] = a
        ring_k = [np.zeros((slots, nkv, hd), F32) for _ in range(p["n_layer"])]
        ring_v = [np.zeros((slots, nkv, hd), F32) for _ in range(p["n_layer"])]
        for il in range(p["n_layer"]):
            pre = f"blk.{il}."
            k = self.mm(pre + "attn_k.weight", a).reshape(T, nkv, hd)
            v = self.mm(pre + "attn_v.weight", a).reshape(T, nkv, hd)
            k = rms_norm(k, self.W[pre + "attn_k_norm.weight"], eps)
            k = self.rope(k, np.arange(T), p["freq_base"])
            out[f"Kcur_injected-{il}"] = k
            out[f"Vcur_injected-{il}"] = v
            for t in range(T):
                ring_k[il][t % slots] = k[t]
                ring_v[il][t % slots] = v[t]

        # the block: the anchor's and the masks' embeddings (the target's, raw), through the layers
        x = self.embd[np.asarray([anchor] + [mask_tok] * (B - 1), dtype=np.int64)]
        out["inp_noise_embd"] = x
        pos = np.arange(s, s + B)
        for il in range(p["n_layer"]):
            pre = f"blk.{il}."
            xin = x
            cur = rms_norm(xin, self.W[pre + "attn_norm.weight"], eps)
            out[f"noise_norm-{il}"] = cur
            dyn = self.mm(pre + "attn_conv_proj.weight", cur)
            cur = self.conv(cur, dyn, self.W[pre + "attn_conv_base"], 0)
            out[f"attn_conv_in-{il}"] = cur
            q = self.mm(pre + "attn_q.weight", cur).reshape(B, nh, hd)
            k = self.mm(pre + "attn_k.weight", cur).reshape(B, nkv, hd)
            v = self.mm(pre + "attn_v.weight", cur).reshape(B, nkv, hd)
            q = rms_norm(q, self.W[pre + "attn_q_norm.weight"], eps)
            k = rms_norm(k, self.W[pre + "attn_k_norm.weight"], eps)
            q = self.rope(q, pos, p["freq_base"])
            k = self.rope(k, pos, p["freq_base"])
            out[f"Qcur-{il}"] = q.reshape(B, nh * hd)
            out[f"Kcur-{il}"] = k.reshape(B, nkv * hd)
            out[f"Vcur-{il}"] = v.reshape(B, nkv * hd)
            ao = self.attn(q, ring_k[il], ring_v[il], k, v, s, slots, p["window"])
            cur = self.mm(pre + "attn_output.weight", ao.reshape(B, nh * hd))
            cur = self.conv(cur, dyn, self.W[pre + "attn_conv_base"], 1)
            out[f"attn_conv_out-{il}"] = cur
            ffn_inp = (cur + xin).astype(F32)                     # the residual add is outside the conv
            out[f"ffn_inp-{il}"] = ffn_inp
            cur = rms_norm(ffn_inp, self.W[pre + "ffn_norm.weight"], eps)
            out[f"ffn_norm-{il}"] = cur
            dyn2 = self.mm(pre + "ffn_conv_proj.weight", cur)
            cur = self.conv(cur, dyn2, self.W[pre + "ffn_conv_base"], 0)
            out[f"ffn_conv_in-{il}"] = cur
            up = self.mm(pre + "ffn_up.weight", cur)
            gt = self.mm(pre + "ffn_gate.weight", cur)
            act = (silu(gt) * up).astype(F32)
            cur = self.mm(pre + "ffn_down.weight", act)
            out[f"ffn_out-{il}"] = cur
            cur = self.conv(cur, dyn2, self.W[pre + "ffn_conv_base"], 1)
            out[f"ffn_conv_out-{il}"] = cur
            x = (cur + ffn_inp).astype(F32)
            out[f"l_out-{il}"] = x
        h = rms_norm(x, self.W["output_norm.weight"], eps)
        out["result_norm"] = h

        # the head (the trunk's output weight) with the drafter's own scale / softcap keys
        ls = self.mm_head(h)
        out["result_output"] = ls

        # the selector: the gate over the mask rows, the candidates the logits' top-k (value-descending,
        # ties to the lower index), the scores, the walk and the packed lattice
        top_k, rank = p["top_k"], p["rank"]
        gate = self.mm("selector_hidden.weight", h[1:])              # (B - 1, rank)
        vocab = ls.shape[1]
        idx = np.broadcast_to(np.arange(vocab), ls[1:].shape)
        order = np.lexsort((idx, -ls[1:].astype(np.float64)))        # value-descending, ties to the lower index
        cand = order[:, :top_k].copy()
        if top_k > 1:
            # ggml's CPU top_k swaps its first two columns ("emphasize that the order is not
            # important") - the walk's pick is invariant under it, the lattice's columns are not
            cand[:, [0, 1]] = cand[:, [1, 0]]
        unary = np.take_along_axis(ls[1:], cand, axis=1)
        pred_cb = self.W["selector_predecessor.weight"]
        succ_cb = self.W["selector_successor.weight"]
        lattice = np.zeros((B, p["dim"]), F32)
        proposals = np.zeros(B - 1, np.int32)
        probs = np.zeros(B - 1, F32)
        prev_idx = 0
        for i in range(B - 1):
            prev_ids = np.asarray([anchor]) if i == 0 else cand[i - 1]
            cond = pred_cb[prev_ids].astype(np.float64) * gate[i].astype(np.float64)[None, :]
            dots = np.einsum("cr,pr->cp", succ_cb[cand[i]].astype(np.float64), cond)
            sc = (unary[i][:, None] + dots.astype(F32)).astype(F32)     # (top_k, n_pred)
            if i == 0:
                sc = np.repeat(sc, top_k, axis=1)                       # the anchor's degenerate column
            row = lattice[i + 1]
            row[:top_k] = cand[i].astype(F32)
            row[top_k:top_k + top_k * top_k] = sc.T.reshape(-1).astype(F32)
            col = sc[:, 0] if i == 0 else sc[:, prev_idx]
            pick = int(np.argmax(col))                                  # the first max
            proposals[i] = cand[i][pick]
            z = np.exp(col.astype(np.float64) - col[pick].astype(np.float64)).sum()
            probs[i] = F32(1.0 / z)
            prev_idx = pick
        out["lattice"] = lattice
        out["proposals"] = proposals
        out["probs"] = probs
        return out

    def mm_head(self, x):
        """The trunk's output weight over x, then the drafter's logit scale / softcap (llama.cpp reads
        both keys from the drafter's metadata; scale 0 / cap 0 leave the value)."""
        ls = (np.asarray(x, np.float64) @ self.head.astype(np.float64).T).astype(F32)
        p = self.p
        if p["logit_scale"] != 0.0:
            ls = (ls * F32(p["logit_scale"])).astype(F32)
        if p["softcap"] > 0.0:
            cap = F32(p["softcap"])
            t = np.tanh((ls * (F32(1.0) / cap)).astype(np.float64)).astype(F32)
            ls = (t * cap).astype(F32)
        return ls