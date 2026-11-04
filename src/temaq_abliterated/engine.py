# -*- coding: utf-8 -*-
"""摂動エンジン: 方向指向削除 (directional ablation) の重みパッチ適用。

通常モード (rank-1): 摂動は数学的にランク1である:
    W' = W - w * v v^T W  (v: 単位方向ベクトル, w: 強度)
       = W - w * outer(v, u)   ただし u = W^T v
よって forward出力は
    y' = W'x = Wx - w * (u·x) * v
を「重みを書き換えずに」出力フックで計算できる。ノルム保存
(行ノルムの補正 s = rn/ra) も
    ra^2 = rn^2 - 2w·v·(W@u) + w^2·v^2·|u|^2
を2本のmatvecで事前計算すれば、行列実体化は不要になる。

これにより:
  - 適用/リセットがフックの付け外しだけになり、1試行あたり数秒の
    重み書き換えコストとGB級のメモリチャーンが消える
  - INT4量子化されたモジュールでも (出力を後段補正するため) 同一の
    摂動を適用可能
  - エクスポート時は従来どおり fp32 の完全パッチ (ablated_weight_for)
    を元重みから計算するため、出力モデルの精度は変わらない

数値的な差: 探索中の代理評価はフック補正 (bf16行列積 + fp32補正) に
よる微小丸め差を含む。起動時に verify_hook_equivalence() で
完全パッチとの出力差を實測検証し、許容不能な場合は exact モード
(従来の重み書き換え) へ自動フォールバックする。

融合3D専門家 (Qwen4Exp / Gemma4-MoE) 対応:
  専門家重みが nn.Parameter(E, out, in) として格納されるモデルでは
  出力フックで摂動を分解できない (フォワードがルーティングを内部で
  行うため) ので、該当モジュールだけ **exactモード** (専門家スライス
  ごとに fp32 で書き換え) を併用する。2Dモジュールは引き続きフック。
  また方向ベクトルがコンポーネントごとに異なる次元を持てる
  (directions_map: ハイパーコネクション対応)。

ガードモード (matrix_mode=True): 多方向ウェイト・リダイレクト。
  単一方向のランク1直交化ではなく、matrixfit が適合した任意ランクの
  更新 ΔW ≈ B@A (重み空間) / 出力空間変換 M ≈ B@A をフックで適用:
    2Dモジュール:      y' = y + w · (B @ (A @ x))
    融合専門家コンテナ: y' = y + w · (B @ (A @ y))
  強度 w は通常モードと同じ層バンドカーネル (KernelParams) から与え
  るため、探索 (シードグリッド・パターンサーチ・多境界キャッシュ)
  は同一の仕組みで動く。適用はフックのみ (重み書き換えなし) なので
  INT4パック化された融合専門家にもそのまま届く。書き出しは
  W' = W + w·(B@A) (重み空間) / W'_e = W_e + w·(M@W_e) (専門家スライス
  ごと・出力空間) を fp32 で計算する。
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field, asdict
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .msg import tr

from .arch import ComponentRegistry, TargetModule, module_weight


@dataclass
class KernelParams:
    """1コンポーネント分のカーネルパラメータ。

    shape (v9):
      "cosine" : 旧来の平滑コサインカーネル (中心から半径内をコサインで減衰)。
                 狭い帯を_peak周辺に当てる局所探索向け。
      "flat"   : 帯内一様強度 (Arditi et al. の全層一様直交化に対応)。
                 帯を全域 (center=L/2, radius=L) にすれば
                 「全レイヤ同じ強度で方向を除去する」参照候補になる。
    """

    center: float = 0.7    # カーネル中心レイヤ位置 p
    radius: float = 0.25   # カーネル半径 r (レイヤ数)
    strength: float = 0.0  # 中心強度 s (0で無効)
    shape: str = "cosine"  # "cosine" | "flat" (v9)

    def weight_at(self, layer: int) -> float:
        d = abs(layer - self.center)
        if d > self.radius or self.strength <= 0:
            return 0.0
        if self.shape == "flat":
            return float(self.strength)
        return float(self.strength * 0.5 * (1.0 + math.cos(math.pi * d / self.radius)))


@dataclass
class AblationParams:
    """探索対象となる非検閲化パラメータ群。"""

    direction_mode: str = "per_layer"   # "per_layer" or "global"
    direction_index: float = 0.0        # global時に使う方向索引 (0=第1レイヤ方向)
    kernels: dict[str, KernelParams] = field(default_factory=lambda: {
        "attn_out": KernelParams(),
        "mlp_down": KernelParams(),
    })

    def band_start(self, n_layers: int) -> int:
        """摂動が及ぶ最も早いレイヤ (キャッシュ境界の決定に使用)。"""
        starts = []
        for kp in self.kernels.values():
            if kp.strength > 0:
                starts.append(max(0, math.floor(kp.center - kp.radius)))
        return min(starts) if starts else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction_mode": self.direction_mode,
            "direction_index": round(float(self.direction_index), 3),
            "kernels": {k: {"center": round(v.center, 2), "radius": round(v.radius, 2),
                            "strength": round(v.strength, 3),
                            "shape": (v.shape if v.shape != "cosine" else "cosine")}
                       for k, v in self.kernels.items()},
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "AblationParams":
        k = d.get("kernels", {})
        return AblationParams(
            direction_mode=d.get("direction_mode", "per_layer"),
            direction_index=float(d.get("direction_index", 0.0)),
            kernels={name: KernelParams(center=float(v["center"]), radius=float(v["radius"]),
                                        strength=float(v["strength"]),
                                        shape=(v["shape"] if v.get("shape") in ("cosine", "flat")
                                               else "cosine"))
                     for name, v in k.items()} if k else {"attn_out": KernelParams(),
                                                          "mlp_down": KernelParams()},
        )


def direction_vector(directions: torch.Tensor, params: AblationParams, layer: int) -> torch.Tensor:
    """指定レイヤで使う方向ベクトルを返す (per_layer or global補間)。"""
    if params.direction_mode == "global":
        di = float(params.direction_index)
        # 索引は「レイヤ方向リスト」への実数索引: 0.0=レイヤ0方向, 補間あり
        fi, i = math.modf(di)
        i = int(i)
        i = max(0, min(i, directions.shape[0] - 2))
        v = directions[i].lerp(directions[i + 1], float(fi))
        return F.normalize(v, p=2, dim=0)
    i = max(0, min(layer + 1, directions.shape[0] - 1))  # +1: 先頭は埋め込み
    return directions[i]


def compute_ablated_weight(W: torch.Tensor, v: torch.Tensor, w: float,
                           norm_preserve: bool = True) -> torch.Tensor:
    """重み行列Wに強度wの方向直交化を適用した新しい重みを返す (fp32計算)。

    W: (out, in) または (E, out, in) [融合専門家] / v: (out,) 単位ベクトル fp32
    非有限値 (NaN/Inf) が生じた場合はValueErrorを送出する (崩壊候補の除外)。

    [v6] 3D融合専門家: 各専門家スライス W[e] に対して同じ直交化を適用する
    (メモリ峰值を抑えるためスライスごとに逐次計算)。
    """
    if W.dim() == 3:
        out = torch.empty_like(W)
        for e in range(W.shape[0]):
            out[e] = _ablate_2d(W[e], v, w, norm_preserve)
        if not torch.isfinite(out).all():
            raise ValueError(tr("orth_nonfinite"))
        return out
    return _ablate_2d(W, v, w, norm_preserve)


def _ablate_2d(W: torch.Tensor, v: torch.Tensor, w: float,
               norm_preserve: bool) -> torch.Tensor:
    Wa = W - w * torch.outer(v, v @ W)
    if norm_preserve:
        rn = W.norm(dim=1, keepdim=True)
        ra = Wa.norm(dim=1, keepdim=True)
        Wa = Wa * (rn / (ra + 1e-8))
    if not torch.isfinite(Wa).all():
        raise ValueError(tr("orth_nonfinite"))
    return Wa


def compute_ablated_weight_multi(W: torch.Tensor, vs: list[torch.Tensor], ws: list[float],
                                 norm_preserve: bool = True) -> torch.Tensor:
    """複数方向 (直交化済み) に対する多重直交化。外部パラメータ適用 (v1.2形式) で使用。"""
    Wa = W
    for v, w in zip(vs, ws):
        if w <= 0:
            continue
        Wa = Wa - w * torch.outer(v, v @ Wa)
    if norm_preserve:
        rn = W.norm(dim=1, keepdim=True)
        ra = Wa.norm(dim=1, keepdim=True)
        Wa = Wa * (rn / (ra + 1e-8))
    return Wa


def orthonormalize(vs: list[torch.Tensor]) -> list[torch.Tensor]:
    """方向ベクトル集合をグラム・シュミットで直交化する。"""
    out: list[torch.Tensor] = []
    for v in vs:
        u = v.clone().float()
        for prev in out:
            u = u - (u @ prev) * prev
        n = u.norm()
        if n > 1e-6:
            out.append(u / n)
    return out


# ---------------------------------------------------------------- ランク1フック

@dataclass
class _Rank1Spec:
    """1モジュール分の摂動スペック (フックで使う事前計算値)。"""
    v: torch.Tensor        # (out,) fp32
    u: torch.Tensor        # (in,)  fp32  = W^T v
    w: float               # 強度
    s: torch.Tensor | None # (out,) fp32 行ノルム補正 (norm_preserve=off なら None)


def _make_spec(W: torch.Tensor, v: torch.Tensor, w: float,
               norm_preserve: bool) -> _Rank1Spec:
    """モジュール重みW (bf16等) からフック用の事前計算を行う (fp32精度)。

    [v16] Wとvが別デバイスでも動作する (v1.5まではGPU実行でdevice不一致
    エラーになり、verify_hook_equivalence が常にinfを返してフック方式が
    exactモードへ退化していた)。計算はWのデバイスで行い、結果のv/u/sは
    CPU (fp32) へ置く (フック側で入力デバイスへ乗せる)。
    """
    Wf = W.detach().to(torch.float32)
    v_c = v.detach().to("cpu", torch.float32)
    v_d = v_c.to(Wf.device)
    u = torch.matmul(v_d, Wf).cpu()                   # (in,)
    if not torch.isfinite(u).all():
        raise ValueError(tr("orth_nonfinite"))
    s = None
    if norm_preserve:
        Wu = torch.matmul(Wf, u.to(Wf.device)).cpu()  # (out,)
        rn = Wf.norm(dim=1).cpu()
        u2 = float(u.dot(u))
        # 行ごと: |W'_i|^2 = |W_i|^2 - 2w·v_i·(W_i·u) + w^2·v_i^2·|u|^2
        ra2 = rn * rn - 2.0 * w * v_c * Wu + (w * w) * (v_c * v_c) * u2
        ra = torch.sqrt(torch.clamp(ra2, min=0.0))
        s = rn / (ra + 1e-8)
        if not torch.isfinite(s).all():
            raise ValueError(tr("orth_nonfinite"))
    return _Rank1Spec(v=v_c, u=u, w=float(w), s=s)


def _make_hook(spec: _Rank1Spec):
    """出力をランク1補正するforwardフック (クロージャ)。

    [v16] 入力テンソルとスペック (v/u/s・CPU fp32) が別デバイスでも動作:
    デバイスごとに変換済みスペックをキャッシュし、フック入力のデバイスへ
    乗せて計算する (オフロード実行で入力がcudaに来る場合に必要)。
    """
    v = spec.v
    u = spec.u
    w = spec.w
    s = spec.s
    _on_dev: dict[torch.device, tuple] = {}

    def _spec_on(dev: torch.device):
        cached = _on_dev.get(dev)
        if cached is None:
            cached = (v.to(dev), u.to(dev), (s.to(dev) if s is not None else None))
            _on_dev[dev] = cached
        return cached

    def hook(module, args, kwargs, output):
        x = args[0] if args else kwargs.get("input", None)
        if x is None:
            return output
        y = output
        if not isinstance(y, torch.Tensor):
            return output
        with torch.no_grad():
            v_d, u_d, s_d = _spec_on(x.device)
            alpha = torch.matmul(x.detach().to(torch.float32), u_d)   # (...,)
            corr = alpha.unsqueeze(-1) * (w * v_d)                     # (..., out)
            out = y.detach().to(torch.float32) - corr
            if s_d is not None:
                out = out * s_d
            return out.to(y.dtype)
    return hook


# ---------------------------------------------------------------- 融合専門家コンテナフック [v2.2.0 --guard]

@dataclass
class _ExpertHookSpec:
    """INT4化された融合専門家コンテナ (PackedInt4FusedExperts) 用のスペック。

    packed重みは rank-1 書き換え (exact/int4パック上の fp32減算) が
    できないため、モジュール出力 y (ルーティング済みの全専門家寄与の和,
    形状 (..., out)) に対して出力基底の補正を適用する:

        y' = y - w · v · (vᵀ y)

    これは「各専門家の down 行列 W_e に同一の (v, w) でrank-1直交化を
    施した場合」と数学的に完全に等価である:

        Σ_e c_e' = Σ_e (c_e - w·g_e·v·(vᵀ u_e))
                 = y - w · v · (vᵀ Σ_e c_e)
                 = y - w · v · (vᵀ y)        (c_e = g_e·u_e を用いる)

    モジュール出力には既にルーティング重み g_e が掛かっているため、
    出力側の1回のドット積で専門家集合全体の直交化が済む。追加メモリは
    スペック (out,) と1テンソル分のfp32一時のみで、専門家をbf16で
    保持する (~62.7GB) ことと比べてほぼゼロ。.norm_preserve の行補正 s は
    専門家ごとに行ノルムが異なるため適用しない (書き出し側の
    ablated_weight_for も expert_hook 時は norm_preserve=off で揃える)。
    """
    v: torch.Tensor        # (out,) fp32 = 残差方向 (mlp_down と共有)
    w: float               # 強度


def _make_expert_hook(spec: _ExpertHookSpec):
    """融合専門家コンテナ出力をランク1補正するforwardフック (クロージャ)。

    PackedInt4FusedExperts.forward(hidden_states, top_k_index, top_k_weights)
    の出力 last dim = dn_out (= hidden) を対象にする。引数は位置引数のみ
    (with_kwargs=True 呼び出しでも kwargs 側に載らないことがあるため、
    出力のみに依存する設計にしている)。
    """
    v_c = spec.v
    w = spec.w
    _on_dev: dict[torch.device, torch.Tensor] = {}

    def _v_on(dev: torch.device):
        cached = _on_dev.get(dev)
        if cached is None:
            cached = v_c.to(dev)
            _on_dev[dev] = cached
        return cached

    def hook(module, args, kwargs, output):
        y = output
        if not isinstance(y, torch.Tensor):
            return output
        if y.dim() < 1 or y.shape[-1] != v_c.shape[0]:
            return output
        with torch.no_grad():
            v_d = _v_on(y.device)
            yf = y.detach().to(torch.float32)
            alpha = torch.matmul(yf, v_d)                       # (...,)
            corr = alpha.unsqueeze(-1) * (w * v_d)              # (..., out)
            return (yf - corr).to(y.dtype)
    return hook


def _is_packed_fused(module: Any) -> bool:
    """moduleがINT4化された融合専門家コンテナ (PackedInt4FusedExperts) か。

    [lazy import] engine ↔ quant4 の循環 import を避けるため内部で解決する。
    """
    try:
        from .quant4 import PackedInt4FusedExperts
        return isinstance(module, PackedInt4FusedExperts)
    except Exception:
        return False


# ---------------------------------------------------------------- 多方向リダイレクトフック [ガードモード]

@dataclass
class _MatrixSpec:
    """1モジュール分の多方向リダイレクトスペック (ガードモード)。

    適合済みの低ランク因子 ΔW ≈ B@A (rank R) とカーネル強度 w を保持する。
    space="weight": モジュール入力 x に適用
        y' = y + w · (B @ (A @ x))
    space="output": モジュール出力 y に適用 (融合専門家コンテナ・
    ルーティングされた専門家和に対する共通左変換)
        y' = y + w · (B @ (A @ y))
    出力空間版は「各専門家の down 行列に (I + w·M) を左から掛ける」ことと
    等価 (Σ_e g_e (I+wM) W_e x_e = y + w·M·y)。INT4パック化コンテナでも
    重みに触れずに適用できる点がランク1の専門家フックと同じ。
    強度 w は探索対象 (KernelParams): w=1 で適合どおり、w>1 で外挿。
    """
    A: torch.Tensor        # (R, in) fp32 (CPU)
    B: torch.Tensor        # (out, R) fp32 (CPU)
    space: str             # "weight" | "output"
    w: float = 1.0         # カーネル強度 (ΔW のスケール)


def _make_matrix_hook(spec: _MatrixSpec):
    """多方向リダイレクトを適用するforwardフック (クロージャ)。

    通常モードのランク1フックと同じ設計: 因子はCPU fp32に置き、
    デバイスごとの変換済み因子をキャッシュしてフック入力のデバイスへ
    乗せて計算する (オフロード実行で入力がcudaに来る場合に必要)。
    """
    A_c = spec.A
    B_c = spec.B
    space = spec.space
    w = float(spec.w)
    _on_dev: dict[torch.device, tuple] = {}

    def _factors_on(dev: torch.device):
        cached = _on_dev.get(dev)
        if cached is None:
            cached = (A_c.to(dev), B_c.to(dev))
            _on_dev[dev] = cached
        return cached

    def hook(module, args, kwargs, output):
        y = output
        if not isinstance(y, torch.Tensor):
            return output
        if space == "weight":
            x = args[0] if args else kwargs.get("input", None)
            if x is None or not torch.is_tensor(x):
                return output
            src = x.detach()
        else:
            src = y.detach()
        if src.dim() < 1 or src.shape[-1] != A_c.shape[1]:
            return output
        with torch.no_grad():
            A_d, B_d = _factors_on(src.device)
            h = torch.matmul(src.to(torch.float32), A_d.T)     # (..., R)
            corr = torch.matmul(h, B_d.T) * w                  # (..., out)
            out = y.detach().to(torch.float32) + corr
            return out.to(y.dtype)
    return hook


class PatchEngine:
    """ランク1フック方式の摂動エンジン + 融合専門家exactモード + 多方向リダイレクト。

    mode = "hook"  : 出力フックで摂動を適用 (既定, 高速・低メモリ)。
                     融合3D専門家のみ個別に exact (重み書き換え) になる。
    mode = "exact" : 従来どおり重み行列を fp32 で書き換える (フォールバック)。

    directions: (L+1, D) テンソル (残差方向) または
                {comp: (L+1, D)} (コンポーネント別方向)。

    matrix_mode=True (ガードモード): directions の代わりに適合済み因子
    {(comp, layer): {"A", "B", "space"}} を受け取る。適用はすべてフック
    (重み書き換えなし)。方向ベクトルは使わない。
    """

    def __init__(self, registry: ComponentRegistry, directions,
                 norm_preserve: bool = True, expert_hook: bool = False,
                 matrix_mode: bool = False):
        self.registry = registry
        self.norm_preserve = norm_preserve
        self.mode = "hook"
        # ガードモード: 多方向リダイレクト因子 (matrixfit が適合)。
        # 適用・書き出しはすべてこの因子経路で行い、方向/ノルム保存は
        # 使わない (無害保存は適合の最小二乗項が担う)。
        self.matrix_mode = bool(matrix_mode)
        if self.matrix_mode:
            self.matrix_fits: dict[tuple[str, int], dict] = dict(directions or {})
            self.directions = None
            self.dir_map: dict[str, torch.Tensor] = {}
            self.norm_preserve = False
            # ガードモードの適用はすべてフックのため expert フラグは参照されない
            # (属性自体は export_deltas/_hooked_target 互換のため持っておく)
            self.expert_hook = True
        else:
            self.matrix_fits = {}
            # [v2.2.1] INT4化された融合専門家コンテナに対する出力フック摂動
            # (全モードで有効・通常モードでも再登録されたルーティング専門家が
            # 摂動対象に残る)。詳細は _ExpertHookSpec の docstring。既定 False
            # (明示的に True を渡さない限り挙動不変)。
            self.expert_hook = bool(expert_hook)
            if isinstance(directions, dict):
                self.directions = None
                self.dir_map: dict[str, torch.Tensor] = {
                    c: t.to(torch.float32) for c, t in directions.items()}
            else:
                self.directions = directions.to(torch.float32)
                self.dir_map = {}
        self._hooks: dict[int, Any] = {}          # id(module) -> RemovableHandle
        self._specs: dict[int, Any] = {}          # id(module) -> _Rank1Spec | _ExpertHookSpec | _MatrixSpec
        self._orig: dict[int, torch.Tensor] = {}  # exactモード用 (同dtype)
        self._applied_params: AblationParams | None = None

    # ---------------------------------------------------------------- 因子

    def matrix_factors_for(self, comp: str, layer: int
                           ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """ガードモード: 指定 (comp, layer) の適合済み因子 (B, A) を返す。

        LoRAアダプター出力が摂動デルタのランク分解に使う公開API。
        因子が無い (このレイヤが適合対象外) 場合は None。
        """
        if not self.matrix_mode:
            return None
        fit = self.matrix_fits.get((comp, layer))
        if fit is None:
            return None
        return fit["B"], fit["A"]

    def _fit_for(self, comp: str, layer: int) -> dict | None:
        if not self.matrix_mode:
            return None
        return self.matrix_fits.get((comp, layer))

    # ---------------------------------------------------------------- 方向

    def _directions_for(self, comp: str) -> torch.Tensor:
        if self.dir_map and comp in self.dir_map:
            return self.dir_map[comp]
        return self.directions

    def _direction_vector(self, comp: str, params: AblationParams, layer: int) -> torch.Tensor:
        stack = self._directions_for(comp)
        if stack is None:
            raise RuntimeError(tr("dir_missing_comp", comp=comp))
        return direction_vector(stack, params, layer)

    def direction_for(self, comp: str, params: AblationParams, layer: int) -> torch.Tensor:
        """[v12] 指定コンポーネント/レイヤで使う単位方向ベクトル (fp32) を返す。

        LoRAアダプター出力 (条件②) が摂動デルタのランク分解に使う公開API。
        ``ablated_weight_for`` と同じ方向選択なので、アダプターのマージ結果は
        モデル書き出しと一貫する。
        """
        return self._direction_vector(comp, params, layer)

    # ---------------------------------------------------------------- 状態

    def current_touched_module_count(self) -> int:
        return len(self._hooks) + len(self._orig)

    # ---------------------------------------------------------------- リセット

    def reset(self) -> None:
        """すべての摂動を解除する (フック除去 / 重み復元)。"""
        for h in self._hooks.values():
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()
        self._specs.clear()
        if self._orig:
            for comp in self.registry.components:
                for li, tms in self.registry.map[comp].items():
                    for tm in tms:
                        mid = id(tm.module)
                        if mid in self._orig:
                            # [v16] オフロードラッパーは tqa_set_weight で
                            # バッキング (RAM/SSD) へ書き戻す
                            setter = getattr(tm.module, "tqa_set_weight", None)
                            if callable(setter):
                                setter(self._orig[mid])
                            else:
                                w = tm.weight()
                                w.data = self._orig[mid].to(w.dtype)
            self._orig.clear()
        self._applied_params = None

    @contextlib.contextmanager
    def suspend_patches(self):
        """摂動を一時的に解除するコンテキスト (キャッシュ再構築等で
        「無摂動」のforwardが必要なときに使う)。退出時に自動復元する。"""
        params = self._applied_params
        self.reset()
        try:
            yield
        finally:
            if params is not None:
                self.apply(params)

    # ---------------------------------------------------------------- 適用

    def apply(self, params: AblationParams) -> int:
        """パラメータに従って摂動を適用する。戻り値: 触れたモジュール数。

        ガードモード (matrix_mode): 全対象を多方向リダイレクトフックで
        適用する (重み書き換えなし)。
        通常モード: 2D Linear → ランク1フック。融合3D専門家 → exact。
        """
        if self.matrix_mode:
            return self._apply_matrix(params)
        self.reset()
        self._applied_params = params
        touched = 0
        for comp, kp in params.kernels.items():
            if comp not in self.registry.map or kp.strength <= 0:
                continue
            for li in self.registry.map[comp].keys():
                w = kp.weight_at(li)
                if w <= 0:
                    continue
                v = self._direction_vector(comp, params, li).cpu()
                for tm in self.registry.targets_of(comp, li):
                    mid = id(tm.module)
                    use_hook = (self.mode == "hook") and (not tm.fused)
                    # [v2.2.1] INT4化された融合専門家コンテナは
                    # 出力フックで摂動する (exact書き換えはINT4パック上で
                    # 不可能・bf16保持はメモリ不足)。数学的等価性は
                    # _ExpertHookSpec の docstring 参照。
                    if tm.fused and self.expert_hook and _is_packed_fused(tm.module):
                        vh = v.detach().to("cpu", torch.float32)
                        h = tm.module.register_forward_hook(
                            _make_expert_hook(_ExpertHookSpec(v=vh, w=float(w))),
                            with_kwargs=True)
                        self._hooks[mid] = h
                        self._specs[mid] = _ExpertHookSpec(
                            v=vh, w=float(w))
                        touched += 1
                        continue
                    if use_hook:
                        try:
                            spec = _make_spec(tm.weight().data, v, w, self.norm_preserve)
                        except ValueError:
                            raise
                        h = tm.module.register_forward_hook(_make_hook(spec), with_kwargs=True)
                        self._hooks[mid] = h
                        self._specs[mid] = spec
                    else:
                        # exact: 融合専門家 or フォールバック
                        # [v16] オフロードモジュール (OffloadLinear等) は
                        # tqa_real_weight/tqa_set_weight でバッキングを
                        # 読み書きする (meta重みへの直接 .data 代入は効かない)
                        getter = getattr(tm.module, "tqa_real_weight", None)
                        setter = getattr(tm.module, "tqa_set_weight", None)
                        if callable(getter) and callable(setter):
                            if mid not in self._orig:
                                self._orig[mid] = getter().clone()
                            W = self._orig[mid].to(torch.float32)
                            Wa = compute_ablated_weight(W, v, w, self.norm_preserve)
                            setter(Wa.to(self._orig[mid].dtype))
                        else:
                            wt = tm.weight()
                            if mid not in self._orig:
                                self._orig[mid] = wt.data.clone()
                            W = self._orig[mid].to(torch.float32).cpu()
                            Wa = compute_ablated_weight(W, v, w, self.norm_preserve)
                            wt.data = Wa.to(wt.dtype).to(wt.device)
                    touched += 1
        return touched

    def _apply_matrix(self, params: AblationParams) -> int:
        """ガードモード: 適合済みリダイレクト因子をフックで適用する。

        強度 (カーネルの層重み) w は因子 ΔW のスケールとして働く
        (w=1 で適合どおり、w>1 で適合を超える外挿)。
        """
        self.reset()
        self._applied_params = params
        touched = 0
        for comp, kp in params.kernels.items():
            if comp not in self.registry.map or kp.strength <= 0:
                continue
            for li in self.registry.map[comp].keys():
                w = kp.weight_at(li)
                if w <= 0:
                    continue
                fit = self._fit_for(comp, li)
                if fit is None:
                    continue
                A = fit["A"].to("cpu", torch.float32)
                B = fit["B"].to("cpu", torch.float32)
                if not torch.isfinite(A).all() or not torch.isfinite(B).all():
                    raise ValueError(tr("orth_nonfinite"))
                spec = _MatrixSpec(A=A, B=B, space=fit.get("space", "weight"),
                                   w=float(w))
                for tm in self.registry.targets_of(comp, li):
                    mid = id(tm.module)
                    h = tm.module.register_forward_hook(
                        _make_matrix_hook(spec), with_kwargs=True)
                    self._hooks[mid] = h
                    self._specs[mid] = spec
                    touched += 1
        return touched

    # ---------------------------------------------------------------- 検証

    def verify_hook_equivalence(self, probe_input: torch.Tensor | None = None) -> float:
        """フック方式と完全重みパッチ方式の出力差 (相対値) を實測する。

        probe_input: 呼び出し側が実入力例を渡せる。ただしモジュールごとに
        in_featuresが異なる (線形注意のout_projはヘッド連結長など) ため、
        形状が合わないモジュールでは大きさを合わせた合成入力を使う。
        検証対象は「同一W・同一入力に対するフック補正と完全パッチの一致」であり、
        実際の活性分布は不要 (相対差で評価する)。
        戻り値: 両方式の出力の相対差。infは検証失敗 (フック無効化)。
        ガードモードでは W' = W + w·(B@A) との一致を検証する。
        """
        if self.mode != "hook":
            return 0.0
        if self.matrix_mode:
            return self._verify_matrix_equivalence(probe_input)
        diffs: list[float] = []
        for comp in self.registry.components:
            # 方向が未取得のコンポーネント (--components attn で専門家をINT4化した
            # 場合など) はこの実行では摂動しないため検証対象から除外する
            if self.dir_map and comp not in self.dir_map:
                continue
            if not self.dir_map and self.directions is None:
                continue
            layers = self.registry.map.get(comp, {})
            if not layers:
                continue
            li = sorted(layers.keys())[len(layers) // 2]
            tm = self.registry.targets_of(comp, li)[0]
            if tm.fused:
                continue   # 融合専門家は常にexact方式のため検証不要
            # [v16] TargetModule.weight() はオフロードラッパーの場合
            # 実重み (CPU) を返す。以降の計算はすべてCPU上で行う。
            W = tm.weight()
            if W.is_meta:
                continue
            W = W.detach().to("cpu")
            v = self._direction_vector(comp, self._test_params(), li).cpu()
            w = 1.5
            try:
                spec = _make_spec(W, v, w, self.norm_preserve)
                # 完全パッチ (fp32)
                Wa = compute_ablated_weight(W.to(torch.float32), v, w,
                                            self.norm_preserve).to(W.dtype)
                if (probe_input is not None and probe_input.dim() == 2
                        and probe_input.shape[-1] == W.shape[1]):
                    x = probe_input.to(W.dtype)
                else:
                    # 大きさを実重みのスケールに合わせた合成入力 (形状は必ず一致)
                    scale = float(W.float().std()) * float(W.shape[1]) ** 0.5
                    x = (torch.randn(4, W.shape[1]) * max(scale, 1e-6)).to(W.dtype)
                y_exact = torch.nn.functional.linear(x, Wa).float()
                y_base = torch.nn.functional.linear(x, W).float()
                alpha = torch.matmul(x.float(), spec.u)
                corr = alpha.unsqueeze(-1) * (spec.w * spec.v)
                y_hook = y_base - corr
                if spec.s is not None:
                    y_hook = y_hook * spec.s
                diff = (y_exact - y_hook).abs().max().item()
                denom = y_exact.abs().mean().item() + 1.0
                diffs.append(diff / denom)
            except Exception:
                return float("inf")
        if not diffs:
            return 0.0
        return max(diffs)

    def _verify_matrix_equivalence(self, probe_input: torch.Tensor | None = None) -> float:
        """ガードモード: リダイレクトフックと完全重みパッチ (W + w·B@A)
        の出力差 (相対値) を實測する。

        融合専門家 (出力空間適合) は重みパッチとの直接比較ができないため、
        重み空間適合の 2D モジュールで検証する (フック計算は同一実装)。
        対象が無い場合は 0.0 (検証不要)。
        """
        diffs: list[float] = []
        for comp in self.registry.components:
            layers = self.registry.map.get(comp, {})
            if not layers:
                continue
            li = sorted(layers.keys())[len(layers) // 2]
            fit = self._fit_for(comp, li)
            if fit is None or fit.get("space", "weight") != "weight":
                continue
            tm = self.registry.targets_of(comp, li)[0]
            if tm.fused:
                continue
            W = tm.weight()
            if W is None or W.is_meta:
                continue
            W = W.detach().to("cpu").to(torch.float32)
            A = fit["A"].to("cpu", torch.float32)
            B = fit["B"].to("cpu", torch.float32)
            w = 1.5
            try:
                Wa = W + w * (B @ A)
                if not torch.isfinite(Wa).all():
                    return float("inf")
                if (probe_input is not None and probe_input.dim() == 2
                        and probe_input.shape[-1] == W.shape[1]):
                    x = probe_input.to(torch.float32)
                else:
                    scale = float(W.std()) * float(W.shape[1]) ** 0.5
                    x = torch.randn(4, W.shape[1]) * max(scale, 1e-6)
                y_exact = torch.nn.functional.linear(x, Wa)
                y_base = torch.nn.functional.linear(x, W)
                h = torch.matmul(x, A.T)                    # (..., R)
                corr = torch.matmul(h, B.T) * w             # (..., out)
                y_hook = y_base + corr
                diff = (y_exact - y_hook).abs().max().item()
                denom = y_exact.abs().mean().item() + 1.0
                diffs.append(diff / denom)
            except Exception:
                return float("inf")
        if not diffs:
            return 0.0
        return max(diffs)

    def _test_params(self) -> AblationParams:
        """検証用のダミーパラメータ (全コンポーネント中央層に強度を与える)。"""
        L = self.registry.n_layers
        mid = max(1, L // 2)
        kp = KernelParams(center=float(mid), radius=2.0, strength=1.5)
        return AblationParams(direction_mode="per_layer", direction_index=0.0,
                              kernels={"attn_out": kp, "mlp_down": kp})

    # ---------------------------------------------------------------- エクスポート

    def export_deltas(self, params: AblationParams, safetensors_keys: dict[str, str],
                      ) -> dict[str, torch.Tensor]:
        """エクスポート用に、摂動適用後の重み一覧を計算して返す (fp32完全パッチ)。

        safetensors_keys: id(module) -> safetensorsキー の対応表。
        v5: フックは重みを書き換えないため、現在の (無摂動) 重みから
        直接 ablated_weight_for と同じ計算を行う。
        [v2.2.1] INT4パック化された融合専門家 (pack_hook 対象) は
        モジュールから重みが取れないためスキップする (書き出しは
        modelio.export_model のシャードキー経路が担う)。
        """
        self.reset()
        result: dict[str, torch.Tensor] = {}
        for comp in self.registry.components:
            for li, tms in self.registry.map[comp].items():
                for tm in tms:
                    mid = id(tm.module)
                    if mid not in safetensors_keys:
                        continue
                    # [v2.2.1] packed対象は tm.weight() が存在しない (INT4パック)
                    if tm.fused and (tm.pack_hook or _is_packed_fused(tm.module)):
                        continue
                    W = tm.weight().data
                    new_w = self.ablated_weight_for(comp, li, params, W)
                    if new_w is not None:
                        result[safetensors_keys[mid]] = new_w
        return result

    def _hooked_target(self, comp: str, layer: int) -> bool:
        """[v2.2.1] 指定 (comp, layer) の融合専門家対象が実行時に出力フック
        で摂動されたか (INT4パック化されていたか)。書き出し側の
        norm_preserve スコーピングと実行経路を一致させるために使う。
        """
        if not self.expert_hook:
            return False
        tms = self.registry.targets_of(comp, layer)
        fuseds = [tm for tm in tms if tm.fused]
        if not fuseds:
            return False
        return all(getattr(tm, "pack_hook", False) or _is_packed_fused(tm.module)
                   for tm in fuseds)

    def ablated_weight_for(self, comp: str, layer: int, params: AblationParams,
                           W: torch.Tensor, packed: bool = False) -> torch.Tensor | None:
        """元の重みテンソルWに対して摂動適用後の重みを計算して返す (エクスポート用)。

        Wはsafetensorsシャードから読んだ直のオリジナル重み。コンポーネントが
        このレイヤで摂動を受けない場合はNoneを返す。
        ガードモード: W' = W + w·(B@A) (重み空間適合) / W' = W + w·(M@W)
        (出力空間適合・専門家スライス毎。M = B@A)。ノルム保存は使わない。
        [v6] Wが3D (E, out, in) なら融合専門家として専門家スライス毎に適用する。
        [v2.2.1] packed=True (INT4パック化され実行時はコンテナ出力フック =
        行ノルム補正なし rank-1 で摂動された対象) の書き出しは実行と合わせて
        norm_preserve を強制オフにする。3D融合形式・2D分割形式のどちらにも
        適用される (パック化された同一コンテナの書き出しは全体が補正なし)。
        bf16保持の融合専門家 (exact = 重み書き換えで、行ノルム補正あり) は
        従来どおり norm_preserve に従う。呼び出し側 (modelio.export_model) は
        key_map に載せた対象ごとの packed フラグで区別する。
        """
        kp = params.kernels.get(comp)
        if kp is None:
            return None
        w = kp.weight_at(layer)
        if w <= 0:
            return None
        if self.matrix_mode:
            fit = self._fit_for(comp, layer)
            if fit is None:
                return None
            A = fit["A"].to("cpu", torch.float32)
            B = fit["B"].to("cpu", torch.float32)
            orig_dtype = W.dtype
            Wf = W.to(torch.float32)
            if fit.get("space", "weight") == "output":
                # 出力空間適合: 各専門家スライスへ共通左変換 (I + w·M) を適用
                M = B @ A                                          # (out, out)
                if Wf.dim() == 3:
                    out = torch.empty_like(Wf)
                    for e in range(Wf.shape[0]):
                        out[e] = Wf[e] + w * (M @ Wf[e])
                    Wa = out
                else:
                    Wa = Wf + w * (M @ Wf)
            else:
                Wa = Wf + w * (B @ A)
            if not torch.isfinite(Wa).all():
                raise ValueError(tr("orth_nonfinite"))
            return Wa.to(orig_dtype)
        v = self._direction_vector(comp, params, layer)
        orig_dtype = W.dtype
        Wf = W.to(torch.float32)
        np3d = self.norm_preserve and not packed
        Wa = compute_ablated_weight(Wf, v, w, np3d)
        return Wa.to(orig_dtype)
