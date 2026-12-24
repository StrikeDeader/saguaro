"""NemoChonk forward pass in numpy: our own transcription of llama.cpp 3ea58b12's graph (src/models/nemochonk.cpp,
llama-graph.cpp build_ffn / build_moe_ffn / build_top_k_mask, delta-net-base.cpp, ggml-cpu ops gated_delta_net and
lightning_indexer), kept to the same numerics: every matmul rounds its activations the way ggml's CPU vec_dot type
for the weight does (BF16 -> bf16, MXFP4 / Q8_0 -> q8_0 blocks as ggml-cpu's SIMD quantizer rounds them, F32 -> none).

Every intermediate a kernel job needs is returned by name (see NAMES in goldens.py); llama.cpp's own dumps check
the seams it names (attn_norm, l_out, indexer scores / top-k, MoE picks, logits).
"""
from __future__ import annotations

import numpy as np

from . import gguf, names
from .geometry import Geometry, from_params


def geometry_from_gguf(r: gguf.Reader) -> Geometry:
    """Rebuild the block list from a llama.cpp-named GGUF's arrays (no pattern string is stored)."""
    a = "nemochonk"
    kv = r.value(f"{a}.attention.head_count_kv")
    ff = r.value(f"{a}.feed_forward_length")
    fe = r.value(f"{a}.expert_feed_forward_length")
    n_mtp = r.value(f"{a}.nextn_predict_layers", 0)
    n = r.value(f"{a}.block_count")
    trunk = n - n_mtp
    pat = "".join(("M" if kv[i] == 0 else "*") + ("-" if ff[i] else "E" if fe[i] else "") for i in range(trunk))
    dmin = r.value(f"{a}.ssm.decay_min")
    params = {
        "dim": r.value(f"{a}.embedding_length"), "head_dim": r.value(f"{a}.attention.key_length"),
        "hidden_dim": max(ff), "n_heads": r.value(f"{a}.attention.head_count"), "n_kv_heads": max(kv),
        "norm_eps": r.value(f"{a}.attention.layer_norm_rms_epsilon"),
        "vocab_size": r.value(f"{a}.vocab_size", len(r.value("tokenizer.ggml.tokens", []))),
        "max_position_embeddings": r.value(f"{a}.context_length"),
        "dsa": {"topk": r.value(f"{a}.attention.indexer.top_k"), "n_heads": r.value(f"{a}.attention.indexer.head_count"),
                "head_dim": r.value(f"{a}.attention.indexer.key_length"),
                "norm_eps": r.value(f"{a}.attention.layer_norm_epsilon")},
        "moe": {"num_experts": r.value(f"{a}.expert_count"), "num_experts_per_tok": r.value(f"{a}.expert_used_count"),
                "routed_scale": r.value(f"{a}.expert_weights_scale"), "expert_hidden_dim": max(fe),
                "num_shared_experts": r.value(f"{a}.expert_shared_count"),
                "expert_latent_dim": r.value(f"{a}.moe_latent_size"),
                "renorm_strategy": "NORMALIZED_SIGMOID" if r.value(f"{a}.expert_weights_norm") else "SIGMOID",
                "router_bias_space": r.value(f"{a}.router_bias_space")},
        "mtp": {"n_layers": 1} if n_mtp else None,
        "hybrid_layer_pattern": pat, "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {"n_qk_heads": r.value(f"{a}.ssm.group_count"), "n_v_heads": r.value(f"{a}.ssm.time_step_rank"),
                "qk_head_dim": r.value(f"{a}.ssm.state_size"),
                "v_head_dim": r.value(f"{a}.ssm.inner_size") // r.value(f"{a}.ssm.time_step_rank"),
                "conv_kernel_size": r.value(f"{a}.ssm.conv_kernel"),
                "decay": {"activation": "softplus", "lower_bound": dmin}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": r.value(f"{a}.hyper_connection.count"),
                                       "retention": {"max_forget": 0.1}}},
    }
    return from_params(params, with_mtp=bool(n_mtp))


def round_act(x: np.ndarray, wtype: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if wtype == "F32":
        return x
    if wtype == "BF16":
        return gguf.bf16_round(x)
    if wtype == "F16":          # this ggml's F16 vec_dot_type is F32: the activations stay f32
        return x
    if wtype in ("MXFP4", "Q8_0", "Q4_0", "Q5_0", "IQ4_NL"):   # ggml-cpu's vec_dot_type Q8_0
        return gguf.q8_0_act(x)
    if wtype.endswith("_K") or wtype.startswith("IQ"):        # vec_dot_type Q8_K (Q2_K .. Q6_K, the IQ2/IQ3s)
        return gguf.q8_K_act(x)
    raise ValueError(wtype)


F32 = np.float32


def rms_norm(x, w, eps):
    """ggml_rms_norm (+ ggml_mul) in ggml-cpu's order: double sum of f32 squares, f32 mean and scale,
    f32 (x * scale) * w; a 1-ulp change here flips the q8_0 ties of the next matmul."""
    x = np.asarray(x, dtype=F32)
    mean = ((x * x).astype(np.float64).sum(-1, keepdims=True) / x.shape[-1]).astype(F32)
    y = x * (F32(1.0) / np.sqrt(mean + F32(eps)))
    return y * np.asarray(w, dtype=F32) if w is not None else y


def layer_norm(x, w, b, eps):
    """ggml_norm + mul + add: f32 mean of a double sum, variance from the SSE 4-lane groups summed in double."""
    x = np.asarray(x, dtype=F32)
    n = x.shape[-1]
    mean = (x.astype(np.float64).sum(-1, keepdims=True).astype(F32) / F32(n)).astype(F32)
    y = x - mean
    sq = y * y
    n4 = n & ~3
    g = sq[..., :n4].reshape(sq.shape[:-1] + (n4 // 4, 4))
    lanes = (g[..., 0] + g[..., 2]) + (g[..., 1] + g[..., 3])
    var = ((lanes.astype(np.float64).sum(-1, keepdims=True) +
            sq[..., n4:].astype(np.float64).sum(-1, keepdims=True)) / n).astype(F32)
    y = y * (F32(1.0) / np.sqrt(var + F32(eps)))
    return y * np.asarray(w, dtype=F32) + np.asarray(b, dtype=F32)


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))).astype(np.float32)


def silu(x):
    x = np.asarray(x, dtype=np.float64)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def softplus(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0)))).astype(np.float32)


def relu2_clamp(x, limit=16.0):
    """build_relu_clamp + ggml_sqr, f32 ops in ggml's order: scale(tanh(scale(x, 1/limit)), limit), relu, sqr."""
    x = np.asarray(x, dtype=F32)
    if limit > 0:
        x = np.tanh(x * F32(1.0 / limit)) * F32(limit)
    x = np.maximum(x, F32(0.0))
    return x * x


def topk_set(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest (ascending index order); -inf entries are never picked past the finite ones."""
    order = np.argsort(-scores, kind="stable")[:k]
    return np.sort(order)


def route(logits, probs, bias, m) -> tuple:
    """build_moe_ffn's selection: bias added in logit or score space, top-k (ids ascending)."""
    sel = (logits if m["router_bias_space"] == "logit" else probs) + np.asarray(bias, F32)
    return sel, np.stack([topk_set(r, m["num_experts_per_tok"]) for r in sel]).astype(np.int32)


def route_weights(probs, ids, m) -> np.ndarray:
    """The picked probs, ggml_sum_rows (double sum) clamped at 2^-14 and divided in f32, times the routed scale."""
    w = np.take_along_axis(np.asarray(probs, F32), ids, 1)
    if m["renorm_strategy"] == "NORMALIZED_SIGMOID":
        w = w / np.maximum(w.astype(np.float64).sum(1, keepdims=True).astype(F32), F32(6.103515625e-5))
    return w * F32(m["routed_scale"])


def _own_picks(picks, own):
    p = picks.copy()
    for t, sel in own.items():
        p[t, :] = -1
        p[t, :len(sel)] = sel
    return p


class Model:
    def __init__(self, path):
        self.r = gguf.Reader(path)
        self.geo = geometry_from_gguf(self.r)
        self.p = self.geo.params
        self.W, self.T, self._lazy = {}, {}, {}
        for name, t in self.r.tensors.items():
            self.T[name] = t.type_name
            if name.endswith("_exps.weight") or name == "token_embd.weight":
                self._lazy[name] = t
            else:
                self.W[name] = gguf.decode(t.type_name, self.r.raw(name), t.shape)

    def w(self, name):
        return self.W[name]

    def __contains__(self, name):
        return name in self.T

    def rows(self, name, idx):
        """Rows idx of a 2-D tensor (numpy order), or expert idx of a 3-D one, decoded on demand."""
        t = self._lazy.get(name)
        if t is None:
            return self.W[name][idx]
        inner = t.shape[:-1]
        per = gguf.nbytes(t.type_name, inner)
        with self.r.path.open("rb") as fh:
            def one(i):
                fh.seek(self.r.data_start + t.offset + int(i) * per)
                return gguf.decode(t.type_name, fh.read(per), inner)
            if np.ndim(idx) == 0:
                return one(idx)
            return np.stack([one(i) for i in np.asarray(idx).reshape(-1)]).reshape(np.shape(idx) + tuple(reversed(inner)))

    def mm(self, name, x):
        """ggml_mul_mat(W, x) for x (..., in) -> (..., out)."""
        xr = round_act(x, self.T[name]).astype(np.float64)
        W = self.W[name]
        out = np.empty(xr.shape[:-1] + (W.shape[0],), np.float32)
        for r0 in range(0, W.shape[0], 16384):     # float64 in slices: the 262K-row head stays a few hundred MB
            out[..., r0:r0 + 16384] = xr @ W[r0:r0 + 16384].astype(np.float64).T
        return out

    # ---- mixers
    def gdp(self, il, x, out, state=None, conv=None):
        g = self.geo
        h, d, v, r, K = g.gdp_h, g.gdp_d, g.gdp_v, g.gdp_r, g.gdp_conv
        Tn = x.shape[0]
        pre = f"blk.{il}."
        qkv = np.concatenate([self.mm(pre + "attn_q.weight", x), self.mm(pre + "attn_k.weight", x),
                              self.mm(pre + "attn_v.weight", x)], axis=1)
        C = qkv.shape[1]
        hist = np.zeros((K - 1, C), np.float32) if conv is None else conv
        padded = np.concatenate([hist, qkv], axis=0)
        cw = self.w(pre + "ssm_conv1d.weight")                   # (C, K)
        conv_out = np.zeros((Tn, C), np.float64)
        for i in range(K):
            conv_out += padded[i:i + Tn].astype(np.float64) * cw[:, i]
        mixed = silu(conv_out)
        q = mixed[:, :h * d].reshape(Tn, h, d)
        k = mixed[:, h * d:h * d * (1 + r)].reshape(Tn, r, h, d)
        val = mixed[:, h * d * (1 + r):].reshape(Tn, r, h, v)
        l2 = lambda a: (a / np.sqrt((a.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6)).astype(np.float32)
        q, k = l2(q), l2(k)
        beta = sigmoid(self.mm(pre + "ssm_beta.weight", x)).reshape(Tn, r, h)
        gg = softplus(self.mm(pre + "ssm_alpha.weight", x) + self.w(pre + "ssm_dt.bias")) * self.w(pre + "ssm_a.weight")
        dmin = g.params["gdp"]["decay"]["lower_bound"]
        if dmin is not None and dmin < 0:
            gg = np.clip(gg, dmin, 0.0)
        S = np.zeros((h, v, d), np.float64) if state is None else state.astype(np.float64).copy()
        core = np.zeros((Tn, h, v), np.float32)
        kf, vf, bf, qf = k.astype(np.float64), val.astype(np.float64), beta.astype(np.float64), q.astype(np.float64)
        for t in range(Tn):                                  # all heads at once: S[h] (v, d)
            S *= np.exp(gg[t].astype(np.float64))[:, None, None]
            for u in range(r):
                delta = (vf[t, u] - np.einsum("hvd,hd->hv", S, kf[t, u])) * bf[t, u][:, None]
                S += delta[:, :, None] * kf[t, u][:, None, :]
            core[t] = np.einsum("hvd,hd->hv", S, qf[t]) / np.sqrt(d)
        gate = silu(self.mm(pre + "attn_gate.weight", x)).reshape(Tn, h, v)
        normed = rms_norm(core * gate, None, self.p["norm_eps"]).reshape(Tn, h * v) * self.w(pre + "ssm_norm.weight")
        y = self.mm(pre + "attn_output.weight", normed)
        out.update({f"gdp_qkv-{il}": qkv, f"gdp_mixed-{il}": mixed, f"gdp_q-{il}": q, f"gdp_k-{il}": k,
                    f"gdp_v-{il}": val, f"gdp_beta-{il}": beta, f"gdp_g-{il}": gg, f"gdp_core-{il}": core,
                    f"gdp_gate-{il}": gate, f"gdp_state-{il}": S.astype(np.float32),
                    f"gdp_conv_state-{il}": padded[-(K - 1):], f"mixer_out-{il}": y})
        return y

    def dsa(self, il, x, out, kv=None, force=None):
        p, pre = self.p, f"blk.{il}."
        nh, hd = p["n_heads"], p["head_dim"]
        ih, idim, top = p["dsa"]["n_heads"], p["dsa"]["head_dim"], p["dsa"]["topk"]
        eps = p["dsa"]["norm_eps"]
        Tn = x.shape[0]
        q = self.mm(pre + "attn_q.weight", x).reshape(Tn, nh, hd)
        k = self.mm(pre + "attn_k.weight", x)
        vv = self.mm(pre + "attn_v.weight", x)
        ik = layer_norm(self.mm(pre + "indexer.attn_k.weight", x), self.w(pre + "indexer.k_norm.weight"),
                        self.w(pre + "indexer.k_norm.bias"), eps)
        iq = self.mm(pre + "indexer.attn_q_b.weight",
                     layer_norm(x, self.w(pre + "indexer.q_norm.weight"), self.w(pre + "indexer.q_norm.bias"), eps))
        iq = iq.reshape(Tn, ih, idim)
        iw = (self.mm(pre + "indexer.proj.weight", x) * np.float32(1.0 / np.sqrt(idim * ih))).astype(np.float32)
        K0, V0, IK0 = (np.zeros((0, hd), np.float32),) * 2 + (np.zeros((0, idim), np.float32),) if kv is None else kv
        Kall, Vall, IKall = np.concatenate([K0, k]), np.concatenate([V0, vv]), np.concatenate([IK0, ik])
        n0, nk = K0.shape[0], Kall.shape[0]
        qk = np.einsum("thd,sd->ths", iq.astype(np.float64), IKall.astype(np.float64))
        score = (np.maximum(qk, 0.0) * iw[:, :, None]).sum(1)
        causal = np.arange(nk)[None, :] <= (n0 + np.arange(Tn))[:, None]
        score = np.where(causal, score, -np.inf).astype(np.float32)
        picks = np.full((Tn, top), -1, np.int32)
        margin = np.full(Tn, np.inf, np.float32)
        allowed = np.zeros((Tn, nk), bool)
        own = {}
        for t in range(Tn):
            nval = n0 + t + 1
            if nval <= top:
                sel = np.arange(nval)
            else:
                srt = np.sort(score[t, :nval])[::-1]
                margin[t] = srt[top - 1] - srt[top]
                sel = topk_set(score[t, :nval], top)
                if force is not None:                   # llama.cpp's picks, for seams past a near-tie
                    own[t] = sel
                    sel = np.sort(force[t][(force[t] >= 0) & (force[t] < nval)])
            picks[t, :len(sel)] = sel
            allowed[t, sel] = True
        att = np.einsum("thd,sd->ths", q.astype(np.float64), Kall.astype(np.float64)) / np.sqrt(hd)
        att = np.where(allowed[:, None, :], att, -np.inf)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = np.einsum("ths,sd->thd", att, Vall.astype(np.float64)).astype(np.float32).reshape(Tn, nh * hd)
        y = self.mm(pre + "attn_output.weight", o)
        out.update({f"dsa_q-{il}": q, f"dsa_k-{il}": k, f"dsa_v-{il}": vv, f"idx_q-{il}": iq, f"idx_k-{il}": ik,
                    f"idx_w-{il}": iw, f"idx_score-{il}": score, f"idx_topk-{il}": picks, f"idx_margin-{il}": margin,
                    **({f"idx_topk_own-{il}": _own_picks(picks, own)} if force is not None else {}),
                    f"kqv-{il}": o, f"mixer_out-{il}": y})
        return y

    # ---- FFNs
    def dense(self, il, x, out):
        pre = f"blk.{il}."
        a = relu2_clamp(self.mm(pre + "ffn_up.weight", x))
        y = self.mm(pre + "ffn_down.weight", a)
        out[f"ffn_out-{il}"] = y
        return y

    def moe(self, il, x, routed, out, force=None):
        p, pre = self.p, f"blk.{il}."
        m = p["moe"]
        used = m["num_experts_per_tok"]
        Tn = x.shape[0]
        logits = self.mm(pre + "ffn_gate_inp.weight", routed)
        probs = sigmoid(logits)
        sel, ids = route(logits, probs, self.w(pre + "exp_probs_b.bias"), m)
        srt = -np.sort(-sel, axis=1)
        out.update({f"moe_probs-{il}": probs, f"moe_sel-{il}": sel, f"moe_margin-{il}": srt[:, used - 1] - srt[:, used]})
        if force is not None:                           # llama.cpp's experts, for seams past a near-tie
            out[f"moe_ids_own-{il}"] = ids
            ids = np.sort(np.asarray(force, np.int32), axis=1)
        wts = route_weights(probs, ids, m)
        lat = self.mm(pre + "ffn_latent_down.weight", routed)
        ut, dt = self.T[pre + "ffn_up_exps.weight"], self.T[pre + "ffn_down_exps.weight"]
        lr = round_act(lat, ut).astype(np.float64)
        slots = np.zeros((Tn, used, lat.shape[1]), np.float32)
        for e in np.unique(ids):
            tt, jj = np.nonzero(ids == e)
            a = relu2_clamp((lr[tt] @ self.rows(pre + "ffn_up_exps.weight", e).astype(np.float64).T).astype(F32))
            slots[tt, jj] = (round_act(a, dt).astype(np.float64) @
                             self.rows(pre + "ffn_down_exps.weight", e).astype(np.float64).T).astype(np.float32)
        acc = np.zeros((Tn, lat.shape[1]), np.float32)
        for j in range(used):
            acc += slots[:, j] * wts[:, j:j + 1]
        routed_out = rms_norm(acc, self.w(pre + "ffn_routed_norm.weight"), p["norm_eps"])
        shared = self.mm(pre + "ffn_down_shexp.weight", relu2_clamp(self.mm(pre + "ffn_up_shexp.weight", x)))
        y = shared + self.mm(pre + "ffn_latent_up.weight", routed_out)
        out.update({f"moe_logits-{il}": logits, f"moe_ids-{il}": ids, f"moe_w-{il}": wts, f"moe_latent-{il}": lat,
                    f"moe_routed-{il}": routed_out, f"moe_shared-{il}": shared, f"ffn_out-{il}": y})
        return y

    # ---- the trunk and the MTP head
    def forward(self, tokens, force=None) -> dict:
        """force: {"moe_ids-N" / "idx_topk-N": llama.cpp's picks} - the ref follows them (its own picks are kept
        as moe_ids_own-N / idx_topk_own-N), so a near-tie flip does not carry into every later seam."""
        force = force or {}
        p, g = self.p, self.geo
        eps = p["norm_eps"]
        out = {}
        x0 = self.rows("token_embd.weight", np.asarray(tokens))
        Tn, S = x0.shape[0], g.n_stream
        streams = np.repeat(x0[:, None, :], S, axis=1).astype(np.float32)

        # the stream ops in ggml-cpu's order: read = vec_dot_f32 over the streams (f32 sum), mix =
        # vec_dot_f16_f32 (F16 weight, f32 activations, double sum), + f32 (write * update)
        def read(wname, nname):
            w = self.w(wname).astype(F32)
            s = w[0] * streams[:, 0]
            for k in range(1, S):
                s = s + w[k] * streams[:, k]
            return rms_norm(s, self.w(nname), eps)

        def write(mixname, wname, upd):
            nonlocal streams
            mix, w = self.w(mixname).astype(F32), self.w(wname).astype(F32)
            prod = (mix[None, :, :, None] * streams[:, None, :, :]).astype(np.float64)
            streams = prod.sum(2).astype(F32) + w[None, :, None] * np.asarray(upd, F32)[:, None, :]

        out["embd"] = x0
        for b in g.blocks:
            if b.mtp:
                continue
            il, pre = b.index, f"blk.{b.index}."
            cur = read(pre + "hc_attn_read.weight", pre + "attn_norm.weight")
            shortcut = read(pre + "hc_moe_read.weight", pre + "ffn_pre_exp_norm.weight") if b.ffn == "moe" else None
            out[f"attn_norm-{il}"] = cur
            y = self.gdp(il, cur, out) if b.mixer == "gdp" else self.dsa(il, cur, out, force=force.get(f"idx_topk-{il}"))
            write(pre + "hc_attn_mix.weight", pre + "hc_attn_write.weight", y)
            if b.ffn != "none":
                f = read(pre + "hc_ffn_read.weight", pre + "ffn_norm.weight")
                out[f"ffn_inp-{il}"] = f
                if shortcut is not None:
                    out[f"shortcut-{il}"] = shortcut
                    y = self.moe(il, f, shortcut, out, force=force.get(f"moe_ids-{il}"))
                else:
                    y = self.dense(il, f, out)
                write(pre + "hc_ffn_mix.weight", pre + "hc_ffn_write.weight", y)
            out[f"l_out-{il}"] = streams.copy()
        h = read("hc_head_read.weight", "output_norm.weight")
        out["result_norm"] = h
        out["logits"] = self.mm("output.weight", h)
        return out

    def mtp(self, tokens, h, force=None) -> dict:
        """Entry k: token k+1 with trunk row h[k] (llama_ref.cpp's MTP batch)."""
        p, eps = self.p, self.p["norm_eps"]
        il = len(self.geo.blocks) - 1
        pre, out = f"blk.{il}.", {}
        e = rms_norm(self.rows("token_embd.weight", np.asarray(tokens[1:])), self.w(pre + "nextn.enorm.weight"), eps)
        hh = rms_norm(h[:-1], self.w(pre + "nextn.hnorm.weight"), eps)
        x = self.mm(pre + "nextn.eh_proj.weight", np.concatenate([e, hh], axis=1))
        cur = rms_norm(x, self.w(pre + "attn_norm.weight"), eps)
        force = force or {}
        resid = x + self.dsa(il, cur, out, force=force.get(f"idx_topk-{il}"))
        cur = rms_norm(resid, self.w(pre + "ffn_norm.weight"), eps)
        routed = rms_norm(x, self.w(pre + "ffn_pre_exp_norm.weight"), eps) \
            if pre + "ffn_pre_exp_norm.weight" in self else cur
        y = resid + self.moe(il, cur, routed, out, force=force.get(f"moe_ids-{il}"))
        mh = rms_norm(y, self.w(pre + "nextn.shared_head_norm.weight"), eps)
        out.update({"mtp_x": x, "h_nextn": mh, "result_norm": mh, "logits": self.mm("output.weight", mh)})
        return out
