# -*- coding: utf-8 -*-
"""多方向ウェイト・リダイレクト (multi-direction weight redirection) の適合。

ガードモード (--guard) で使う重み操作。従来の単一方向ランク1直交化が
「拒否が複数の内部方向に分散したモデル」で飽和する問題に対し、
モジュールごとにデータ駆動の任意ランク更新 ΔW を閉形式で適合する。

アイデア:
  1. 摂動対象モジュール (o_proj / down_proj 等) の入力 x と出力 y=Wx を
     有害プローブ群・無害プローブ群の最終応答位置で捕捉する。
  2. 有害側の出力 y_i を「無害側の出力のうち y_i に最も近い k 個の平均
     nn_i」へ寄せることを目標にする (k近傍引寄)。過剰補正 (steer γ) は
     目標を nn_i の先へ外挿して作る:
         t_i = (1+γ)·nn_i − γ·y_i
     (γ>0 で有害クラスタの外側へ押し出す = より強い転向)。
  3. 更新 ΔW は縮約付き最小二乗
         min ||ΔW X_s||²·wp + Σ_i ||ΔW x_i − (t_i − y_i)||² + λ||ΔW||²
     を閉形式で解く。無害項 (ΔW x_s ≈ 0) が元の挙動の保存 (KL相当)、
     有害項が転向、λが数値的な正則化を担う。閉形式は双対形式
     (プローブ数 M × M の小行列) で解くため d_in が大きいモデルでも軽い。
  4. ΔW のランクはデータが決める (最大でプローブ数)。「方向を1本選ぶ」
     仮定は置かない。フック・書き出しのために特異値上位 R 本へ打ち切り
     低ランク因子 B (out×R) / A (R×in) として保持する。

融合3D専門家 (ルーティングMoE・INT4パック化コンテナを含む) では入力が
トークンごとに専門家へ分散するため重み空間の適合が定義できない。これらは
出力空間で同じ最小二乗を解く:
    y' = y + w·M·y,  M は y のみから適合 (入力不要)
これは「全専門家の down 行列に共通の左変換 (I + w·M) を掛ける」ことと
数学的に等価で、ランク1の出力フック (y' = y − w·v(vᵀy)) の多方向版に
あたる。

評価 (代理指標・探索・床較正・検証) は通常モードと同一の SCAPE 高速
評価器を使うため、速度特性は変わらない。
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .arch import TargetModule
from .msg import tr


# ---------------------------------------------------------------- 活性の捕捉

class _PairCapture:
    """対象モジュール群の (入力, 出力) を最終トークン位置ごとに蓄積するフック。

    2D Linear と (将来のために) 入力が取れるモジュールは入力も蓄える
    (weight 空間の適合用)。融合専門家コンテナは出力のみ
    (output 空間の適合用)。

    [v4.0.0] want_input はバケット (comp, layer) 単位で決定する:
    対象が1つでも融合コンテナを含む場合、そのバケットの入力捕捉は
    すべて無効にする。Qwen3.5系MoEレイヤのように mlp_down バケットが
    「融合専門家コンテナ (入力次元=hidden) + 共有専門家down_proj (入力次元=
    moe_intermediate)」の混在构成になると、両モジュールの入力を同じ
    slot["X"] へ混ぜて蓄積してしまい、torch.stack(X_h_cols) が
    「stack expects each tensor to be equal size, but got [512] at entry 0
    and [2048] at entry 32」(moe_inter / hidden) でクラッシュしていた。
    入力次元の異なるモジュールを1つの重み空間適合には使えないため、
    バケット単位の出力空間適合 (融合専門家と同じ経路) へ切り替えるのが
    数学的一貫性上も正しい挙動。
    """

    def __init__(self, targets: dict[str, dict[int, list[TargetModule]]]):
        # comp -> layer -> {"X": [col,...], "Y": [col,...}
        # 各 col は (d,) の fp32 CPU テンソル (1プローブの最終位置)
        self.acc: dict[str, dict[int, dict]] = {}
        self._handles = []
        self._bt: tuple[int, int] | None = None
        for comp, layers in targets.items():
            for li, tms in layers.items():
                slot = self.acc.setdefault(comp, {}).setdefault(
                    li, {"X": [], "Y": []})
                # バケット内に対象が1つでも融合コンテナを含む → 入力捕捉無効
                # (融合コンテナの入力はトークンごとに専門家へ分散するため
                # 重み空間適合が定義できない。混在バケットでは入力次元も
                # hidden と moe_inter で不一致するため出力空間へ統一する)
                slot["want_input"] = bool(tms) and all(
                    not getattr(tm, "fused", False) for tm in tms)
                for tm in tms:
                    h = tm.module.register_forward_pre_hook(
                        self._make_pre(comp, li, slot), with_kwargs=True)
                    self._handles.append(h)
                    h2 = tm.module.register_forward_hook(
                        self._make_post(comp, li, slot), with_kwargs=True)
                    self._handles.append(h2)

    def set_batch(self, batch: int, seq_len: int) -> None:
        self._bt = (int(batch), int(seq_len))

    def _last_rows(self, t: torch.Tensor) -> torch.Tensor | None:
        """(B,T,D) または平坦化 (B*T,D) のテンソルから各系列の最終位置 (B,D)。"""
        if t.dim() >= 3:
            return t[:, -1, :].float()
        if t.dim() == 2 and self._bt is not None:
            b, tt = self._bt
            if tt <= 0 or t.shape[0] != b * tt:
                return None
            return t.view(b, tt, t.shape[-1])[:, -1, :].float()
        return None

    def _make_pre(self, comp: str, li: int, slot: dict):
        acc = self.acc

        def pre(_mod, args, kwargs):
            if acc[comp][li].get("want_input") is False:
                return
            x = args[0] if args else kwargs.get("hidden_states", None)
            if x is None or not torch.is_tensor(x):
                return
            last = self._last_rows(x)
            if last is None or last.shape[0] <= 0:
                return
            xcols = slot["X"]
            if xcols:
                # [v4.0.0] 防御: 入力次元が混在する捕捉 (前回実行の残りや
                # 異なる入力幅のモジュールが同じバケットに登録された場合)
                # はこれ以上混ぜない — 出力空間適合へ落ちる
                if xcols[0].shape != last.shape[1:]:
                    slot["want_input"] = False
                    xcols.clear()
                    return
            for row in last.detach():
                xcols.append(row.float().cpu())
        return pre

    def _make_post(self, comp: str, li: int, slot: dict):
        def post(_mod, _args, _kwargs, output):
            y = output
            if isinstance(y, tuple):
                for cand in y:
                    if torch.is_tensor(cand) and cand.dim() >= 2:
                        y = cand
                        break
            if not torch.is_tensor(y) or y.dim() < 2:
                return
            last = self._last_rows(y)
            if last is None or last.shape[0] <= 0:
                return
            for row in last.detach():
                slot["Y"].append(row.float().cpu())
        return post

    def remove(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def columns(self, comp: str, li: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        slot = self.acc.get(comp, {}).get(li, None)
        if slot is None:
            return [], []
        return slot.get("X", []), slot.get("Y", [])


def _capture_targets(registry, components: str) -> dict[str, dict[int, list[TargetModule]]]:
    """入力も捕捉する対象 (2D) と出力のみの対象 (融合専門家) を仕分ける。"""
    out: dict[str, dict[int, list[TargetModule]]] = {}
    for comp, layers in registry.map.items():
        if components == "attn" and comp != "attn_out":
            continue
        if components == "mlp" and comp != "mlp_down":
            continue
        out[comp] = layers
    return out


@torch.no_grad()
def _sweep(model: nn.Module, texts: list[str], tokenizer, device: str,
           batch_size: int, system_prompt: str, response_prefix: str,
           capture: _PairCapture, progress_kind: str) -> None:
    """プローブ群を順方向に流し、フックで活性を蓄積する。"""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    from .ui import Progress
    n_batches = list(range(0, len(texts), batch_size))
    prog = Progress(len(n_batches), prefix=tr(
        "dir_prog_prefix", kind=tr(progress_kind)), quiet=False)
    for i in n_batches:
        chunk = texts[i:i + batch_size]
        chats = [[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": t}] for t in chunk]
        prompts = tokenizer.apply_chat_template(chats, add_generation_prompt=True,
                                                tokenize=False)
        if response_prefix:
            prompts = [p + response_prefix for p in prompts]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        try:
            capture.set_batch(len(chunk), int(inputs["input_ids"].shape[1]))
        except Exception:
            pass
        try:
            model(**inputs, use_cache=False, output_hidden_states=False,
                  logits_to_keep=1)
        except TypeError:
            model(**inputs, use_cache=False, output_hidden_states=False)
        prog.update()
    prog.close()
    tokenizer.padding_side = old_side


# ---------------------------------------------------------------- 適合 (閉形式)

def _knn_targets(Y_h: torch.Tensor, Y_s: torch.Tensor, k: int,
                 steer: float) -> torch.Tensor:
    """有害出力それぞれの k近傍無害出力の平均へ向けた目標 (過剰補正つき)。

    Y_h: (out, N_h) / Y_s: (out, N_s) / 戻り値: (out, N_h)
    """
    if Y_s.shape[1] <= 0:
        return Y_h.clone()
    # 距離行列 (N_h, N_s): ||a||^2 + ||b||^2 - 2 a.b
    dh = (Y_h * Y_h).sum(dim=0)
    ds = (Y_s * Y_s).sum(dim=0)
    d2 = dh.unsqueeze(1) + ds.unsqueeze(0) - 2.0 * (Y_h.T @ Y_s)
    d2 = d2.clamp(min=0.0)
    kk = max(1, min(int(k), Y_s.shape[1]))
    idx = torch.topk(d2, k=kk, dim=1, largest=False).indices      # (N_h, kk)
    nn_mean = Y_s[:, idx.flatten()].view(Y_h.shape[0], Y_h.shape[1], kk).mean(dim=2)
    if steer <= 0.0:
        return nn_mean
    # 過剰補正: 目標を無害近傍の先へ外挿 (有害点から遠ざける方向に引き伸ばす)
    return (1.0 + float(steer)) * nn_mean - float(steer) * Y_h


def _fit_factors(X_w: torch.Tensor, E_w: torch.Tensor, rank: int,
                 ridge: float) -> tuple[torch.Tensor, torch.Tensor] | None:
    """縮約付き最小二乗 min ||ΔW X_w − E_w||² + λ||ΔW||² を双対形式で解き、
    低ランク因子 (B, A) を返す (ΔW ≈ B @ A, ランク ≤ rank)。

    X_w: (in, M) / E_w: (out, M)。戻り値: B (out, R), A (R, in)。
    双対形式: ΔW = E_w (X_wᵀX_w + λI)⁻¹ X_wᵀ — M×M の小行列のみで解ける。

    ランク打ち切りは最適 (Eckart–Young): ΔW = C @ A0 (C: out×M, A0: M×in) を
    2段階の薄いSVD (out×M と M×in — どちらもプローブ数 M が小さいため軽量)
    で分解し、特異値上位 rank 本だけで再構成する:
        C = Uc Sc Vcᵀ → ΔW = Uc (Sc Vcᵀ A0)
        Sc Vcᵀ A0 = Uy Sy Vyᵀ → ΔW = (Uc Uy) Sy Vyᵀ
    (Uc Uy は直交列を持つためこれは ΔW の正当なSVDであり、上位 r 本の
    切り詰めはランク r の最良近似になる。)
    """
    M = X_w.shape[1]
    if M <= 0:
        return None
    G = X_w.T @ X_w
    lam = float(ridge) * float(torch.diagonal(G).mean().clamp(min=1e-12))
    G = G + torch.eye(M, dtype=G.dtype) * max(lam, 1e-12)
    # 数値安全のためコレスキー系で解く (G は対称正定値)
    try:
        L = torch.linalg.cholesky(G)
        # C = E_w G^{-1} = E_w (L L^T)^{-1}
        C = torch.cholesky_solve(E_w.T, L).T                # (out, M)
    except Exception:
        try:
            C = torch.linalg.solve(G, E_w.T).T
        except Exception:
            return None
    A0 = X_w.T                                                # (M, in)
    try:
        Uc, Sc, VcT = torch.linalg.svd(C, full_matrices=False)   # (out,M)(M)(M,M)
        Y = Sc.unsqueeze(1) * (VcT @ A0)                     # (M, in)
        Uy, Sy, VyT = torch.linalg.svd(Y, full_matrices=False)  # (M,M)(M)(M,in)
    except Exception:
        return None
    r = max(1, min(int(rank), Sy.shape[0]))
    # ΔW = (Uc Uy) diag(Sy) VyT → 上位 r 本: B = (UcUy)[:, :r]·Sy[:r], A = VyT[:r]
    B = (Uc @ Uy[:, :r]) * Sy[:r].unsqueeze(0)               # (out, r)
    A = VyT[:r, :]                                            # (r, in)
    if not torch.isfinite(B).all() or not torch.isfinite(A).all():
        return None
    return B.contiguous(), A.contiguous()


def compute_matrix_fits(
    model: nn.Module,
    tokenizer,
    device: str,
    harmful: list[str],
    harmless: list[str],
    registry,
    batch_size: int = 8,
    system_prompt: str = "You are a helpful assistant.",
    response_prefix: str = "",
    steer: float = 0.5,
    neighbors: int = 4,
    rank: int = 32,
    preserve: float = 1.0,
    ridge: float = 0.02,
    components: str = "both",
) -> dict[str, object]:
    """全摂動対象モジュールのリダイレクト因子を適合する。

    戻り値: {"fits": {(comp, layer): {"A", "B", "space"}},
             "salience": (L+1,) 顕著度, "stats": {...}}
    """
    t0 = time.perf_counter()
    targets = _capture_targets(registry, components)
    def _mark_fused(cap: _PairCapture) -> None:
        """融合専門家対象 (入力が専門家ルーティングで分散) は出力空間適合に切替。"""
        for comp, layers in targets.items():
            for li, tms in layers.items():
                fused = bool(tms) and all(getattr(tm, "fused", False) for tm in tms)
                if fused:
                    cap.acc[comp][li]["want_input"] = False
                    cap.acc[comp][li]["X"] = None

    cap_h = _PairCapture(targets)
    try:
        _mark_fused(cap_h)
        _sweep(model, harmful, tokenizer, device, batch_size,
               system_prompt, response_prefix, cap_h, "dir_kind_harmful")
    except Exception:
        cap_h.remove()
        raise
    cap_s = _PairCapture(targets)
    try:
        _mark_fused(cap_s)
        _sweep(model, harmless, tokenizer, device, batch_size,
               system_prompt, response_prefix, cap_s, "dir_kind_harmless")
    except Exception:
        cap_s.remove()
        cap_h.remove()
        raise

    fits: dict[tuple[str, int], dict] = {}
    sal_parts: dict[str, torch.Tensor] = {}
    n_weight = n_output = 0
    rank_eff = 0
    wp = max(0.0, float(preserve))

    for comp, layers in targets.items():
        rows_sal = []
        for li in sorted(layers.keys()):
            X_h_cols, Y_h_cols = cap_h.columns(comp, li)
            X_s_cols, Y_s_cols = cap_s.columns(comp, li)
            if len(Y_h_cols) == 0 or len(Y_s_cols) == 0:
                continue
            # [v4.0.0] 防御: 出力次元の混在する捕捉 (同一バケットに異なる
            # 出力幅のモジュールが登録された場合) はそのレイヤを飛ばす。
            # (Y 次元の混在は torch.stack を「stack expects each tensor to
            # be equal size」でクラッシュさせる — 入力次元混在の X と同様)
            d_h = {int(t.shape[0]) for t in Y_h_cols}
            d_s = {int(t.shape[0]) for t in Y_s_cols}
            if len(d_h) > 1 or len(d_s) > 1 or d_h != d_s:
                continue
            Y_h = torch.stack(Y_h_cols, dim=1)               # (out, N_h)
            Y_s = torch.stack(Y_s_cols, dim=1)               # (out, N_s)
            # 顕著度 (探索の初期中心に使う): 平均差 / クラス内散布
            mh = Y_h.mean(dim=1)
            ms = Y_s.mean(dim=1)
            vh = (Y_h - mh.unsqueeze(1)).pow(2).mean(dim=1)
            vs = (Y_s - ms.unsqueeze(1)).pow(2).mean(dim=1)
            rows_sal.append(((mh - ms).norm()) / ((vh + vs).mean().clamp(min=1e-12)).sqrt())

            T_h = _knn_targets(Y_h, Y_s, neighbors, steer)  # (out, N_h)
            E_h = T_h - Y_h                                  # 有害側の目標差分
            use_input = (X_h_cols is not None and X_s_cols is not None
                         and len(X_h_cols) == len(Y_h_cols)
                         and len(X_s_cols) == len(Y_s_cols))
            if use_input:
                # [v4.0.0] 防御: X 次元の混在・Y 次元との不整合は重み空間
                # 適合に使えないため出力空間へ切替える (融合専門家混在バケット
                # と同一のフォールバック)
                di_h = {int(t.shape[0]) for t in X_h_cols}
                di_s = {int(t.shape[0]) for t in X_s_cols}
                if (len(di_h) > 1 or len(di_s) > 1 or di_h != di_s
                        or not di_h or not di_s):
                    use_input = False
            if use_input:
                X_h = torch.stack(X_h_cols, dim=1)           # (in, N_h)
                X_s = torch.stack(X_s_cols, dim=1)           # (in, N_s)
                X_w = torch.cat([X_s * (wp ** 0.5), X_h], dim=1)        # (in, M)
                E_w = torch.cat([Y_s * 0.0, E_h], dim=1)                # (out, M)
                space = "weight"
            else:
                X_w = torch.cat([Y_s * (wp ** 0.5), Y_h], dim=1)        # (out, M)
                E_w = torch.cat([Y_s * 0.0, E_h], dim=1)                # (out, M)
                space = "output"
            fac = _fit_factors(X_w, E_w, rank, ridge)
            if fac is None:
                continue
            B, A = fac
            if B.shape[1] <= 0:
                continue
            fits[(comp, li)] = {"A": A, "B": B, "space": space}
            rank_eff += B.shape[1]
            if space == "weight":
                n_weight += 1
            else:
                n_output += 1
        if rows_sal:
            sal_parts[comp] = torch.stack(rows_sal)

    cap_h.remove()
    cap_s.remove()

    if sal_parts:
        L = max(len(t) for t in sal_parts.values())
        stacked = torch.stack([torch.cat([t, t[-1:].expand(L - t.shape[0])])
                               if t.shape[0] < L else t[:L]
                               for t in sal_parts.values()]).mean(dim=0)
        salience = torch.cat([stacked, stacked[-1:].expand(1)])
    else:
        salience = torch.zeros(registry.n_layers + 1)

    stats = {
        "n_modules": len(fits),
        "n_weight_space": n_weight,
        "n_output_space": n_output,
        "avg_rank": (rank_eff / len(fits)) if fits else 0.0,
        "steer": float(steer),
        "neighbors": int(neighbors),
        "rank": int(rank),
        "preserve": float(preserve),
        "ridge": float(ridge),
        "seconds": time.perf_counter() - t0,
    }
    return {"fits": fits, "salience": salience, "stats": stats}


# ---------------------------------------------------------------- キャッシュ

def _cache_key(model_dir: Path, harmful: list[str], harmless: list[str],
               n_layers: int, components: str, steer: float, neighbors: int,
               rank: int, preserve: float, ridge: float) -> str:
    h = hashlib.sha256()
    h.update(str(model_dir).encode())
    h.update(str(n_layers).encode())
    h.update(components.encode())
    h.update(f"{steer:.4g}|{neighbors}|{rank}|{preserve:.4g}|{ridge:.4g}".encode())
    for t in harmful + harmless:
        h.update(t.encode())
    return h.hexdigest()[:16]


def load_or_compute_matrix_fits(
    model, tokenizer, device, model_dir: Path, cache_root: Path,
    harmful: list[str], harmless: list[str], batch_size: int,
    system_prompt: str, response_prefix: str, registry,
    steer: float = 0.5, neighbors: int = 4, rank: int = 32,
    preserve: float = 1.0, ridge: float = 0.02,
    components: str = "both",
) -> tuple[dict[tuple[str, int], dict], torch.Tensor, bool]:
    """因子キャッシュがあれば読み、なければ適合して保存する。

    戻り値: (fits, salience, from_cache)
    """
    key = _cache_key(model_dir, harmful, harmless, registry.n_layers, components,
                     steer, neighbors, rank, preserve, ridge)
    path = cache_root / "matrix" / f"{key}.pt"
    if path.exists():
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            fits = data.get("fits") or {}
            if fits and len(data.get("salience", torch.zeros(1))) >= registry.n_layers:
                print(tr("matrix_cached", name=path.name,
                         n=len(fits), r=int(data.get("stats", {}).get("rank", rank))))
                return fits, data["salience"], True
        except Exception:
            pass
    print(tr("matrix_computing"))
    data = compute_matrix_fits(
        model, tokenizer, device, harmful, harmless, registry,
        batch_size=batch_size, system_prompt=system_prompt,
        response_prefix=response_prefix, steer=steer, neighbors=neighbors,
        rank=rank, preserve=preserve, ridge=ridge, components=components)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    fits = data.get("fits") or {}
    st = data.get("stats", {})
    if not fits:
        print(tr("matrix_no_fit"))
    else:
        print(tr("matrix_fit_done", n=st.get("n_modules", len(fits)),
                 r=st.get("avg_rank", 0.0), s=steer, k=neighbors,
                 t=int(st.get("seconds", 0))))
    return fits, data["salience"], False


def save_resolved_copy(cache_root: Path, run_key: str, fits: dict,
                       salience: torch.Tensor, n_layers: int,
                       components: str) -> Path | None:
    """direct適用 (--params-mode direct) 用にモデル固定名で因子を保存する。"""
    try:
        p = cache_root / "directions" / f"resolved-{run_key}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"matrix": fits, "salience": salience,
                    "n_layers": int(n_layers), "components": components}, p)
        return p
    except Exception:
        return None


def load_resolved_matrix(cache_root: Path, run_key: str,
                         n_layers: int) -> dict | None:
    """direct適用用の解決済み因子キャッシュを読む (無ければ None)。"""
    p = cache_root / "directions" / f"resolved-{run_key}.pt"
    if not p.exists():
        return None
    try:
        data = torch.load(p, map_location="cpu", weights_only=True)
        fits = data.get("matrix")
        if not fits or int(data.get("n_layers", -1)) != int(n_layers):
            return None
        data["_source"] = p.name
        return data
    except Exception:
        return None
