"""A numpy reference of the DMTP drafter for Qwen4-35B-A3B (Piggy12/Qwen4-35B-A3B-dmtp, Apache-2.0; SGLang
DFlash2DraftModel with use_hc + the DMTP T1 residual, github.com/Sylvan820/sglang-dmtp: models/dflash.py,
speculative/dmtp_qsa_worker.py, dmtp_qsa_contract.py, layers/hyperconnection.py), CPU only, fp32.  Extends
tools/qwen4_dflash/dflash2_ref.py (RadixArk DFlash2) with what DMTP changes:

  block      [A, T1, M+1 .. M+6] (mask_mode consecutive: slot k >= 1 holds mask_token_id + k - 1, slot 1 is T1),
             embedded with the target's token_embd; slot 1 += proj(down_proj(RMSNorm_w(h_MTP))) (rank 256, no SiLU),
             h_MTP = the native MTP's head input (its final mixer output) that predicted T1.
  layers     4 hyper-connection streams (hc_count 4, rank-256 gated residual per sublayer, per-branch zero-centred
             norm), the sublayer reads the mix: attention (16 q / 2 kv heads of 256, Gemma q/k norms, partial RoPE 64
             of 256 dims neox, theta 1e7 = M-RoPE with equal t/h/w, sigmoid output gate on the conv'd input) and a
             SwiGLU MLP (512) clipped at +-1000, each wrapped in the DFlash2 dynamic 2-tap grouped conv; the block is
             bidirectional; layers 0-3 see context keys pos >= query pos - 2048 (sliding window 2049), layer 4 all.
  final      the final hyper-connection mixer (no norm) -> the target head.
  drafts     rows 1 .. 6 (the T1 row and the next five; QSA DMTP, scored_query_slots 1..6) -> top-16 -> the
             selector walk from T1.  Proposals: T1 (native MTP) + 6 = 7, verify window 8.
  context    taps per committed position (feature_source post_next_hc_mix): the attention mix input of target layers
             1, 11, 21, 31 and the final mixer output (target_layer_ids 0, 10, 20, 30, 39) -> fc -> hidden_norm
             (zero-centred) -> per layer K (k_norm, rope) and V; context = positions < the anchor's.

  python dmtp_ref.py accept DMTP_DIR DUMP          acceptance per anchor over a dump (dump_dmtp_taps.cpp)
  python dmtp_ref.py case DMTP_DIR DUMP OUT.bin     one anchor's block, for the engine's GPU check

The target's embedding / head: DMTP_NPY_DIR (embd.npy, head.npy dequantized from the GGUF); npy_dir() resolves it.
"""
import json
import os
import struct
import sys

import numpy as np

_LEGACY_NPY = "/data/llm/saguaro-dm1-dmtp-data/npy"


def npy_dir() -> str:
    """The folder with embd.npy / head.npy (the target's embedding and head, dequantized from the GGUF):
    DMTP_NPY_DIR, else the dev tree's own folder - a hardcoded Linux path, useless everywhere else - while it
    is there; with neither, says so instead of failing on a path that cannot exist on this machine."""
    d = os.environ.get("DMTP_NPY_DIR", "").strip()
    if d:
        return d
    if os.path.isdir(_LEGACY_NPY):
        return _LEGACY_NPY
    raise SystemExit("DMTP_NPY_DIR is not set: point it at the folder with embd.npy and head.npy "
                     "(the target's embedding and head, dequantized from the GGUF)")


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = np.frombuffer(f.read(b - a), dtype=np.uint16)
            assert v["dtype"] == "BF16", (k, v["dtype"])
            out[k] = (raw.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
    return out


def q8_0_weights(w):
    """The values the engine's Q8_0 copy of `w` holds (dmtp.cpp quantize_q8_0: d = amax / 127 kept as fp16, q = lround(v / d))."""
    r = w.reshape(-1, 32).astype(np.float32)
    amax = np.abs(r).max(1, keepdims=True)
    d = (amax / np.float32(127.0)).astype(np.float32)
    idv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, 1), 0).astype(np.float32)
    v = r * idv
    q = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return (q * d.astype(np.float16).astype(np.float32)).reshape(w.shape).astype(np.float32)


def q8_act(x, half_scale=False):
    """The planar int8 activations of df2_gemm (d = amax / 127, q = rint(v * 127 / amax)); half_scale: q8_1's fp16 d (the head)."""
    shp = x.shape
    r = np.ascontiguousarray(x, np.float32).reshape(-1, 32)
    amax = np.abs(r).max(1, keepdims=True)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    if half_scale:   # ggml q8_1: q = roundf(x / d)
        d = (amax / np.float32(127.0)).astype(np.float32)
        v = r * np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, 1), 0).astype(np.float32)
        q = np.sign(v) * np.floor(np.abs(v) + 0.5)
        return (q * d.astype(np.float16).astype(np.float32)).reshape(shp)
    q = np.rint(r * inv)
    return (q * (amax / np.float32(127.0)).astype(np.float32)).reshape(shp).astype(np.float32)


def rms(x, w, eps, centred=False):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return y * ((1.0 + w) if centred else w)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class DMTP:
    def __init__(self, ddir, embed, head, score_start=None, emulate=False, full_window=None):
        with open(os.path.join(ddir, "config.json")) as f:
            cfg = json.load(f)
        dc = cfg["dflash_config"]
        self.N, self.L = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.NH, self.NKV, self.HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps = cfg["rms_norm_eps"]
        self.rot = int(self.HD * cfg["partial_rotary_factor"])
        self.theta = cfg["rope_theta"]
        self.window = cfg["sliding_window"] - 1          # SGLang window_left: key pos >= query pos - window
        self.full = [t == "full_attention" for t in cfg["layer_types"]]
        self.hc, self.hc_lr = dc["hc_count"], dc["hc_lowrank"]
        self.gs, self.ks = dc["conv_group_size"], dc["conv_kernel_size"]
        self.block = dc["block_size"]
        self.mask_id = dc["mask_token_id"]
        self.consecutive = dc.get("mask_mode") == "consecutive"
        self.top_k = dc["selector_top_k"]
        self.clip_mlp = float(dc.get("clip_mlp_output") or 0.0)
        self.clip_attn = float(dc.get("clip_attn_output") or 0.0)
        self.tail = dc["dflash_proposal_token_count"]
        slots = dc.get("scored_query_slots", list(range(1, 1 + self.tail)))
        self.score_start = slots[0] if score_start is None else score_start
        self.res_eps = float(dc.get("mtp_t1_residual_eps", self.eps))
        assert dc.get("use_hc") and dc.get("use_final_hc_mixer") and dc.get("has_final_layernorm") is False
        assert dc.get("use_attn_output_gate") and dc["zero_centered_gamma"]["block_norms"]
        assert dc["zero_centered_gamma"]["hidden_norm"] and not dc.get("mtp_t1_residual_norm_zero_centered_gamma")
        assert cfg.get("is_causal") is False and self.block == 8 and self.tail == 6
        self.taps = dc["target_layer_ids"]
        self.w = load_safetensors(os.path.join(ddir, "model.safetensors"))
        self.embed, self.head = embed, head
        self.inv_freq = 1.0 / (self.theta ** (np.arange(0, self.rot, 2, dtype=np.float64) / self.rot))
        self.Kc = self.Vc = None
        self.emulate = emulate
        if full_window:   # the engine's cap on the full-attention layer's context (dmtp.cpp: full_window)
            self.full_window = int(full_window)
        else:
            self.full_window = None
        if emulate:   # what the GPU multiplies by: the matrices as Q8_0 (vectors, norms, bases and the codebooks stay as they are)
            for k in list(self.w):
                v = self.w[k]
                if v.ndim == 2 and "codebook" not in k:
                    self.w[k] = q8_0_weights(v)

    def mm(self, x, name):
        """x @ W.T as the engine's GEMM: Q8 weights (emulated at load) times int8 activations."""
        if self.emulate:
            x = q8_act(x)
        return x @ self.w[name].T

    def win(self, l):
        if self.full[l]:
            return self.full_window   # None: everything
        return self.window

    def block_ids(self, anchor, t1):
        ids = [anchor] + [self.mask_id + (k - 1 if self.consecutive else 0) for k in range(1, self.block)]
        ids[1] = t1
        return ids

    def rope(self, x, pos):
        """x [n, heads, HD]: neox rotation of the first `rot` dims."""
        fr = np.asarray(pos, np.float64)[:, None] * self.inv_freq[None, :]
        cos = np.cos(np.concatenate([fr, fr], -1)).astype(np.float32)[:, None]
        sin = np.sin(np.concatenate([fr, fr], -1)).astype(np.float32)[:, None]
        r, h = x[..., : self.rot], self.rot // 2
        rh = np.concatenate([-r[..., h:], r[..., :h]], -1)
        return np.concatenate([r * cos + rh * sin, x[..., self.rot:]], -1)

    def set_context(self, feats):
        """feats [n, 5 N]: row j = position j."""
        w = self.w
        h = rms(self.mm(feats, "fc.weight"), w["hidden_norm.weight"], self.eps, True)
        n = h.shape[0]
        self.Kc, self.Vc = [], []
        for l in range(self.L):
            p = "layers.%d.self_attn." % l
            k = rms(self.mm(h, p + "k_proj.weight").reshape(n, self.NKV, self.HD), w[p + "k_norm.weight"], self.eps, True)
            self.Kc.append(self.rope(k, np.arange(n)).transpose(1, 0, 2))
            self.Vc.append(self.mm(h, p + "v_proj.weight").reshape(n, self.NKV, self.HD).transpose(1, 0, 2))

    def push_context(self, pos0, feats, cap=1 << 20):
        """Incremental context (dmtp_check.py): rows pos0 .. pos0 + n - 1 into position-indexed K/V."""
        w = self.w
        if self.Kc is None:
            self.Kc = [np.zeros((self.NKV, 0, self.HD), np.float32) for _ in range(self.L)]
            self.Vc = [np.zeros((self.NKV, 0, self.HD), np.float32) for _ in range(self.L)]
        n = feats.shape[0]
        need = pos0 + n
        h = rms(self.mm(feats, "fc.weight"), w["hidden_norm.weight"], self.eps, True)
        for l in range(self.L):
            if self.Kc[l].shape[1] < need:
                grow = max(need, 2 * self.Kc[l].shape[1], 4096)
                for arr in (self.Kc, self.Vc):
                    a = np.zeros((self.NKV, grow, self.HD), np.float32)
                    a[:, : arr[l].shape[1]] = arr[l]
                    arr[l] = a
            p = "layers.%d.self_attn." % l
            k = rms(self.mm(h, p + "k_proj.weight").reshape(n, self.NKV, self.HD), w[p + "k_norm.weight"], self.eps, True)
            self.Kc[l][:, pos0:need] = self.rope(k, np.arange(pos0, need)).transpose(1, 0, 2)
            self.Vc[l][:, pos0:need] = self.mm(h, p + "v_proj.weight").reshape(n, self.NKV, self.HD).transpose(1, 0, 2)

    def hc_mix(self, pre, x):
        """GatedResidual.mix: x [b, hc N] -> (mixed [b, N], normed [b, hc N])."""
        w, N, hc = self.w, self.N, self.hc
        b = x.shape[0]
        xn = rms(x.reshape(b, hc, N), w[pre + "hc_norm.weight"].reshape(hc, N), self.eps, True).reshape(b, hc * N)
        lo = self.mm(xn, pre + "input_mix_weight_down.weight")
        g = sigmoid(self.mm(silu(lo * np.float32(1.0 / hc)), pre + "input_mix_weight_up.weight"))
        return (g * xn).reshape(b, hc, N).mean(1), xn

    def hc_combine(self, pre, out, x, xn):
        b = x.shape[0]
        inj = 2.0 * sigmoid(self.mm(xn, pre + "block_inject_weight.weight") / self.hc)   # [b, hc]
        return (x.reshape(b, self.hc, self.N) + out[:, None, :] * inj[:, :, None]).reshape(b, self.hc * self.N)

    def conv(self, x, dyn, base):
        b, N = x.shape
        g = N // self.gs
        xb = x.reshape(b, g, self.gs)
        out = np.zeros_like(xb)
        for o in range(base.shape[0]):
            vals = xb if o == 0 else np.concatenate([np.zeros((o, g, self.gs), np.float32), xb[:-o]], 0)
            out += (base[o].reshape(1, g, self.gs) + dyn[:, o, :, None]) * vals
        return out.reshape(b, N)

    def residual(self, hmtp):
        w = self.w
        x = rms(hmtp[None].astype(np.float32), w["mtp_prefix_conditioner.norm.weight"], self.res_eps)
        return self.mm(self.mm(x, "mtp_prefix_conditioner.down_proj.weight"), "mtp_prefix_conditioner.proj.weight")[0]

    def draft(self, s, anchor, t1, hmtp, ctx_lo=0, embeds=None):
        """The block for anchor A at position s (context: positions < s) with T1 = the MTP's pick and its hidden: the 7
        proposals (T1 + the selector's 6)."""
        w = self.w
        b, N, NH, NKV, HD = self.block, self.N, self.NH, self.NKV, self.HD
        g = N // self.gs
        ids = self.block_ids(anchor, t1)
        e = (self.embed[ids] if embeds is None else embeds).astype(np.float32).copy()
        e[1] = e[1] + self.residual(hmtp)
        self.last_embeds = e.copy()
        x = np.tile(e, (1, self.hc))
        pos = np.arange(s, s + b)
        for l in range(self.L):
            p = "layers.%d." % l
            wl = self.win(l)
            lo = max(ctx_lo, 0 if wl is None else s - wl)   # the earliest key any row can see; rows narrow it below
            lo = min(lo, s)
            kpos = np.concatenate([np.arange(lo, s), pos])
            d = pos[:, None] - kpos[None, :]
            vis = np.ones_like(d, bool) if wl is None else (d <= wl)
            vis[:, s - lo:] = True   # the block itself: bidirectional
            m, xn = self.hc_mix(p + "attn_hc.", x)
            dyn = self.mm(m, p + "attention_conv.kernel_projection.weight").reshape(b, 2, self.ks, g)
            base = w[p + "attention_conv.base_kernel"]
            hin = self.conv(m, dyn[:, 0], base[0])
            sa = p + "self_attn."
            q = rms(self.mm(hin, sa + "q_proj.weight").reshape(b, NH, HD), w[sa + "q_norm.weight"], self.eps, True)
            k = rms(self.mm(hin, sa + "k_proj.weight").reshape(b, NKV, HD), w[sa + "k_norm.weight"], self.eps, True)
            v = self.mm(hin, sa + "v_proj.weight").reshape(b, NKV, HD)
            q, k = self.rope(q, pos), self.rope(k, pos)
            K = np.concatenate([self.Kc[l][:, lo:s], k.transpose(1, 0, 2)], 1)
            V = np.concatenate([self.Vc[l][:, lo:s], v.transpose(1, 0, 2)], 1)
            rep = NH // NKV
            sc = np.einsum("bhd,hkd->hbk", q, np.repeat(K, rep, 0)) * np.float32(1.0 / np.sqrt(HD))
            sc = np.where(vis[None], sc, -np.inf)
            sc = sc - sc.max(-1, keepdims=True)
            att = np.exp(sc)
            att /= att.sum(-1, keepdims=True)
            o = np.einsum("hbk,hkd->bhd", att, np.repeat(V, rep, 0)).reshape(b, NH * HD)
            o = o * sigmoid(self.mm(hin, sa + "output_gate_proj.weight"))
            o = self.conv(self.mm(o, sa + "o_proj.weight"), dyn[:, 1], base[1])
            if self.clip_attn:
                o = np.clip(o, -self.clip_attn, self.clip_attn)
            x = self.hc_combine(p + "attn_hc.", o, x, xn)
            m, xn = self.hc_mix(p + "mlp_hc.", x)
            dyn = self.mm(m, p + "mlp_conv.kernel_projection.weight").reshape(b, 2, self.ks, g)
            base = w[p + "mlp_conv.base_kernel"]
            hin = self.conv(m, dyn[:, 0], base[0])
            mo = self.mm(silu(self.mm(hin, p + "mlp.gate_proj.weight")) * self.mm(hin, p + "mlp.up_proj.weight"), p + "mlp.down_proj.weight")
            mo = self.conv(mo, dyn[:, 1], base[1])
            if self.clip_mlp:
                mo = np.clip(mo, -self.clip_mlp, self.clip_mlp)
            x = self.hc_combine(p + "mlp_hc.", mo, x, xn)
        fin, _ = self.hc_mix("hc_mixer.", x)
        rows = fin[self.score_start : self.score_start + self.tail]
        logits = (q8_act(rows, True) if self.emulate else rows) @ self.head.T
        cand = np.argsort(-logits, axis=-1, kind="stable")[:, : self.top_k]
        unary = np.take_along_axis(logits, cand, -1)
        hp = self.mm(rows, "candidate_selector.hidden_projection.weight")
        A, B = w["candidate_selector.predecessor_codebook"], w["candidate_selector.successor_codebook"]
        pred, path = t1, [t1]
        for i in range(self.tail):
            sc = unary[i] + B[cand[i]] @ (A[pred] * hp[i])
            pred = int(cand[i][int(np.argmax(sc))])
            path.append(pred)
        self.last_fin, self.last_cand, self.last_unary = fin, cand, unary
        return path


MAGIC = 0x444D5450


def read_dump(path):
    """dump_dmtp_taps.cpp: header (magic, n, n_prompt, n_embd, ntap, has_mtp), tokens[n], taps[n][ntap * N], (h_MTP[n][N], MTP argmax[n]);
    row p of the MTP pair is (h_{p-1}, x_p): its argmax predicts x_{p+1}."""
    with open(path, "rb") as f:
        magic, n, n_prompt, N, nt, has_mtp = struct.unpack("<6i", f.read(24))
        assert magic == MAGIC, hex(magic)
        n_taps = n   # every row has its taps (the tool decodes one more greedy step, not stored)
        toks = np.frombuffer(f.read(4 * n), np.int32)
        taps = np.frombuffer(f.read(4 * n_taps * nt * N), np.float32).reshape(n_taps, nt * N)
        hm = am = None
        if has_mtp:
            hm = np.frombuffer(f.read(4 * n * N), np.float32).reshape(n, N)
            am = np.frombuffer(f.read(4 * n), np.int32)
    return n_prompt, toks, taps, hm, am


def target():
    d = npy_dir()
    return np.load(os.path.join(d, "embd.npy"), mmap_mode="r"), np.load(os.path.join(d, "head.npy"))


def main():
    mode, ddir, dump = sys.argv[1:4]
    n_prompt, toks, taps, hm, am = read_dump(dump)
    assert hm is not None, "the dump has no MTP rows"
    embed, head = target()
    D = DMTP(ddir, embed, head, score_start=int(os.environ["SCORE_START"]) if "SCORE_START" in os.environ else None,
             emulate=os.environ.get("EMULATE") == "1", full_window=int(os.environ["FULL_WINDOW"]) if "FULL_WINDOW" in os.environ else None)
    if mode == "accept":
        # anchor A = toks[s] at s (context taps 0 .. s-1); T1 = the MTP's pick for s+1 from (h_{s-1}, A); accepted = the
        # proposals equal to the greedy continuation toks[s+1 ..], in order; tokens per verify step = accepted + 1
        D.set_context(taps)
        stride = int(os.environ.get("STRIDE", "1"))
        total = steps = 0
        hist, t1ok = [], 0
        cum = np.zeros(8)
        for s in range(n_prompt, min(len(taps), len(toks) - 1), stride):
            path = D.draft(s, int(toks[s]), int(am[s]), hm[s])
            ref = toks[s + 1 : s + 1 + len(path)]
            a = 0
            while a < len(ref) and path[a] == int(ref[a]):
                a += 1
            t1ok += path[0] == int(ref[0])
            total += a + 1
            steps += 1
            hist.append(a)
            for d in range(1, 8):
                cum[d] += min(a, d) + 1
            if os.environ.get("VERBOSE"):
                print("s=%d a=%d drafts=%s ref=%s" % (s, a, path, ref.tolist()), flush=True)
        print("anchors %d, T1 (MTP) right %.1f %%, accepted per step %.2f, tokens per verify step %.2f (by drafts verified: %s), histogram %s" % (
            steps, 100.0 * t1ok / steps, (total - steps) / steps, total / steps,
            " ".join("%d %.2f" % (d, cum[d] / steps) for d in range(1, 8)), np.bincount(hist, minlength=8).tolist()))
    elif mode == "case":
        out = sys.argv[4]
        s = int(os.environ.get("ANCHOR", str(n_prompt + 8)))
        D.set_context(taps[:s])
        path = D.draft(s, int(toks[s]), int(am[s]), hm[s])
        with open(out, "wb") as f:
            f.write(struct.pack("<5i", s, int(toks[s]), int(am[s]), taps.shape[1], D.block))
            f.write(np.ascontiguousarray(taps[:s]).tobytes())
            f.write(np.ascontiguousarray(hm[s], np.float32).tobytes())
            f.write(np.asarray(path, np.int32).tobytes())
            f.write(np.ascontiguousarray(D.last_embeds, np.float32).tobytes())
            f.write(np.ascontiguousarray(D.last_fin, np.float32).tobytes())
            f.write(np.ascontiguousarray(D.last_cand, np.int32).tobytes())
            f.write(np.ascontiguousarray(D.last_unary, np.float32).tobytes())
        print("case: anchor %d at %d, T1 %d, path %s" % (int(toks[s]), s, int(am[s]), path))


if __name__ == "__main__":
    main()
