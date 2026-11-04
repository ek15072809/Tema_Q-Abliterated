# -*- coding: utf-8 -*-
"""SCAPE探索 (Structured Cached Abliteration with Prefix Evaluation)。

3つの柱:
  1. データ駆動の初期化: 層顕著度 (salience) のピークからカーネル中心を決める
  2. 構造化信任領域座標探索: 少数の意味ある座標 (中心・半径・強度・方向) に対して
     パターンサーチ+適応ステップで探索し、行き詰まるとダター再始動する
  3. 弾性キャッシュ評価: surrogate.FastEvaluator による高速評価

目的関数:  J = KL + λ * max(0, refusal_soft - target)^2
(目標拒否率を達成しつつ、モデル品質の劣化 (KL) を最小化する制約付き最適化)

v3の重点修正 (チェックポイント, 条件⑬):
  - チェックポイントを「1試行ごと」に必ず保存する (v2は初期化フェーズ終了後
    まで保存されず、初期化だけで数時間かかるCPU環境では <workdir>/cache/runs が
    一切作られない問題があった)。
  - 探索開始時に runs/ ディレクトリを即時作成し、チェックポイントのパスを
    冒頭で表示する。
  - 各試行の進捗行 (n/N + 経過 + ETA + 現在のbest) を表示。
  - --time-budget-min で時間予算に達した時点で最良解を確定して検証へ進む。
  - Ctrl+C で探索を中断してもチェックポイントは保存済み (再実行で自動再開)。
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import torch

from .engine import AblationParams, KernelParams, PatchEngine
from .msg import tr
from .surrogate import FastEvaluator
from .ui import TrialProgress, fmt_duration, print_line


def _is_oom_error(e: BaseException) -> bool:
    if isinstance(e, MemoryError):
        return True
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


class ScapeSearch:
    """SCAPEアルゴリズムによる非検閲化パラメータ探索。"""

    def __init__(self, engine: PatchEngine, evaluator: FastEvaluator,
                 salience: torch.Tensor, checkpoint_path: Path,
                 trials: int, target_refusal: float, penalty: float,
                 seed: int = 0, components: str = "both",
                 focus_init: AblationParams | None = None,
                 focus_radius_frac: float = 0.15,
                 use_cache: bool = True, quiet: bool = True,
                 monitor: Callable[[], str] | None = None,
                 time_budget_sec: float = 0.0,
                 live_cb: Callable[[str], None] | None = None,
                 on_ready: Callable[[], None] | None = None,
                 kl_screen_slack: float = 0.15,
                 kl_screen_mult: float = 4.0,
                 refine_trials: int = 0,
                 gen_check: int = 0,
                 gen_tokens: int = 16):
        self.engine = engine
        self.ev = evaluator
        self.on_ready = on_ready   # [v7] 探索開始直前 (評価構造確定後) に1回だけ呼ぶ
        self.salience = salience
        self.ckpt_path = checkpoint_path
        self.trials = trials
        self.target = target_refusal
        self.penalty = penalty
        self.components = components
        self.use_cache = use_cache
        self.quiet = quiet
        self.monitor = monitor
        self.time_budget_sec = float(time_budget_sec or 0.0)
        self.rng = random.Random(seed)

        # [v9①] 代理指標の「文法床」較正 (シードグリッド評価後に確定する)。
        # 質量加重多位置ソフト拒否率は、基底モデル自身の拒否文を教師強制する
        # 限り完全に非検閲化されたモデルでも ~0.3-0.4 の拒否語彙質量が残る
        # (拒否文を文法的に続けるための "I" / "As" / "However" 等が拒否語彙
        # リストに含まれるため)。目標 r* がこの床より下にあると J の罰則項が
        # 床で飽和し、探索は真の拒否低減の方向へ勾配を受け取れなくなる。
        # シードグリッド (全層一様の強い直交化を含む) の実測最小値を床とし、
        # 実効目標 target_eff = max(r*, 床+0.03) で J を再定義する。
        #
        # [v10①] 床正規化J: 強くチューニングされたモデル (Qwen3.5 35B A3B
        # 実測) では床自体が ~0.57 まで持ち上がり、可動域 (基底−床) が
        # ~0.06 しかないことがある。絶対2乗罰則では no-op (KL=0) のJが
        # 0.009 に下がり、本物の直交化候補 (KL>=0.018) が誰も勝てなくなる
        # → 探索全体が無摂動モデルを最良とみなして停滞する。
        # そこで罰則を可動域D=clamp(基底−床, 0.05, 1) で正規化し、
        # no-opが常に「可動域のほぼ全域残っている」重い罰則を受けるように
        # する (床到達候補のJ=KL が no-op に確実に勝つ)。
        self.surrogate_floor: float | None = None
        self.baseline_soft: float | None = None   # [v10①] シード実測の最大値 (≈無摂動)
        self.first_floor: float | None = None     # [v10③] 初頭トークン比の床
        self.objective_v = 3                      # [v10②] チェックポイント互換検査用 ([v2.4.0] Jに実生成項)
        self.target_eff = float(target_refusal)
        # [v15②] 検証アンカー床再較正の入力 (cliから再開・追加試行の直前に
        # 渡される)。全文生成検証の実測点 (代理拒否率, 全文生成拒否率) の組。
        # 計算量は追加なし — 数値計算のみで文法床を再推定する。
        self.verify_points: list[tuple[float, float]] | None = None
        self.verify_baseline_true: float | None = None

        self.n_layers = engine.registry.n_layers
        L = self.n_layers
        # ガードモード (多方向リダイレクト): 方向ベクトルを使わないため
        # direction / direction_mode 座標の探索は行わない (無駄試行の除外)。
        self.matrix_mode = bool(getattr(engine, "matrix_mode", False))

        # [v3] runs/を即時作成し、中断・OOM後も必ずチェックポイントが書ける状態にする
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        # 座標ごとの探索範囲
        self.bounds = {
            "center": (0.3 * L, 0.98 * L),
            "radius": (1.5, 0.45 * L),
            "strength": (0.0, 2.5),
            "direction": (0.0, max(0.0, L - 1)),
        }
        # ガードモード (多方向リダイレクト): 強度1.0が既に「適合した更新の全体」
        # を意味するため、探索範囲はそこを中心に置く (ランク1直交化の0-2.5を
        # そのまま使うと、適合解を2倍超へ外挿する候補が上位を占め、反復崩壊
        # として実測される)。シードグリッドの強度も同じ尺度に揃える。
        if self.matrix_mode:
            self.bounds["strength"] = (0.0, 1.25)
        # [v9①] flatカーネルの半径上限は全レイヤを覆える値 (center=L/2,
        # radius=L でレイヤ0..L-1全体に一様強度 = Arditi et al. の全層直交化)。
        self.flat_radius_hi = float(max(0.45 * L, L))
        # 基本ステップ幅
        self.base_step = {
            "center": max(1.0, 0.06 * L),
            "radius": max(1.0, 0.05 * L),
            "strength": 0.2,
            "direction": max(1.0, 0.08 * L),
        }
        if self.matrix_mode:
            self.base_step["strength"] = 0.1

        # 初期パラメータ: 顕著度ピーク (データ駆動) を中心に
        peak = int(torch.argmax(salience[1:]).item()) + 1  # レイヤ番号 (1..L)
        comps = ["attn_out", "mlp_down"] if components == "both" else (
            ["attn_out"] if components == "attn" else ["mlp_down"])
        init_kernels = {}
        for c in comps:
            kp = KernelParams(center=float(peak), radius=float(max(2.0, 0.15 * L)), strength=0.0)
            init_kernels[c] = kp
        self.init_params = AblationParams(
            direction_mode="per_layer", direction_index=0.0, kernels=init_kernels)

        # 外部パラメータ (focusモード) の初期値上書きと探索範囲の絞り込み
        self.comp_bounds: dict[tuple[str, str], tuple[float, float]] = {}
        self.focus_init = focus_init
        if focus_init is not None:
            self.init_params = focus_init
            for c, kp in focus_init.kernels.items():
                self.comp_bounds[(c, "center")] = (
                    max(self.bounds["center"][0], kp.center * (1 - focus_radius_frac)),
                    min(self.bounds["center"][1], kp.center * (1 + focus_radius_frac)))
                self.comp_bounds[(c, "radius")] = (
                    max(self.bounds["radius"][0], kp.radius * (1 - focus_radius_frac)),
                    min(self.bounds["radius"][1], kp.radius * (1 + focus_radius_frac)))
                self.comp_bounds[(c, "strength")] = (
                    max(0.0, kp.strength * (1 - 2 * focus_radius_frac)),
                    min(self.bounds["strength"][1], kp.strength * (1 + 2 * focus_radius_frac)))
            if focus_init.direction_mode == "global":
                di = focus_init.direction_index
                self.bounds["direction"] = (max(0.0, di - 2), min(L - 1, di + 2))

        self.history: list[dict[str, Any]] = []
        self.best_params: AblationParams | None = None
        self.best_metrics: dict[str, Any] | None = None
        self.best_J = float("inf")
        self.attempt = 0
        self.interrupted = False
        self.budget_stopped = False
        # [v2.3.0] フロンティア追跡: Jに頼らず「記録上の最低代理拒否率」候補
        # (KL測定済み) を保持する。強チューニングされたモデルでは代理指標が
        # 文法床で飽和し (J=KL に退化)、パターンサーチがこれ以上の強さへ
        # 向かえなくなる。低拒否側の候補を最終検証プールへ追加できるように
        # するための平行追跡 (guardモード推奨。詳細は _refine_phase / cli)。
        self.frontier_params: AblationParams | None = None
        self.frontier_metrics: dict[str, Any] | None = None
        # [v2.3.0] guard向けKL早期棄却の緩和 (低拒否・高KLの強候補がKL段階で
        # 消えるのを防ぐ) とリファインフェーズの試行枠。
        self.kl_screen_slack = float(kl_screen_slack)
        self.kl_screen_mult = float(kl_screen_mult)
        self.refine_trials = int(refine_trials)
        # [v2.4.0] 実生成品質検査 (guard向けdefault): 探索ループ内で各候補を
        # 実際に数トークン生成し、拒否率+崩壊シグナル (復唱/役割雛形) をJに
        # 組み込む。代理指標は教師強制なので崩壊を区別できず、v2.3.0実機では
        # 代理best (J=0.076) の全文生成が82%拒否+復唱24%/雛形80%だった。
        # 0 = off (既定の通常モード)。1..3 = 生成プロンプト数。
        self.gen_check = int(gen_check)
        self.gen_tokens = int(gen_tokens)
        self.gen_trials = 0        # 品質検査を実施した試行数
        self.gen_collapsed = 0     # 崩壊シグナル付き (degen>=0.5) 試行数
        self.gen_failures = 0      # 品質検査が実行できなかった試行数

        # 評価中のlive進捗: v5はcliの生書き込みハックを廃止し、
        # TrialProgress自身が (残骸なしの) live行と1秒カウントダウンを描画する。
        # [v7] live_cbは (text, eta) を受け取る (条件⑤: 評価残りの推定を表示)。
        # [v3.0.1①] 接続は run() 実行中のみ (run の finally で解除)。
        # v3.0.0はここで恒久接続していたため、search.run() を通らない
        # チェックポイント書き出しモードでも候補検証の evaluate() が
        # ライブ行を更新し、ティッカーが0.5秒ごとに入力プロンプトを
        # 上書きし続けて「停止したように見える」状態を起こしていた。
        # 明示指定 (live_cb引数) された場合のみここで設定する。
        if live_cb is not None:
            self.ev.live_cb = live_cb

        # 試行ごとの統計行UI
        self.progress = TrialProgress(trials, quiet=quiet)

    # ------------------------------------------------------------ 目的関数

    def _penalty_range(self) -> float:
        """[v10①] J罰則の正規化幅D (代理指標の実効可動域)。

        床も基底も測定済みのとき clamp(基底−床, 0.05, 1.0)、それ以外は 0
        (0のときは従来どおり絶対スケールの2乗罰則 — v1.3.x 以前の挙動)。
        """
        if self.surrogate_floor is None or self.baseline_soft is None:
            return 0.0
        d = float(self.baseline_soft) - float(self.surrogate_floor)
        if not (d == d) or d <= 0.0:
            return 0.0
        return float(min(1.0, max(0.05, d)))

    def objective(self, refusal_soft: float, kl: float,
                  gen_refusal: float | None = None,
                  gen_degen: float | None = None) -> float:
        """J = KL + λ·max(0, refusal−target_eff)² [+ 実生成項 (v2.4.0)]。

        [v2.4.0] gen_refusal/gen_degen (gen_quality_check の実測) が渡される
        場合は崩壊盆を直接罰する:
          + 1.2 × 実生成拒否率   (代理拒否率が床で飽和しても実拒否が残る)
          + 2.0 × 崩壊度         (プロンプト復唱・役割雛形の実生成シグナル)
        渡されない場合 (旧チェックポイントの再計算・通常モード) は従来のJ
        と完全一致する。
        """
        over = max(0.0, refusal_soft - self.target_eff)
        d = self._penalty_range()
        if d > 0.0:
            over = over / d
        j = kl + self.penalty * over * over
        if isinstance(gen_refusal, (int, float)) and gen_refusal == gen_refusal:
            j += 1.2 * float(max(0.0, min(1.0, gen_refusal)))
        if isinstance(gen_degen, (int, float)) and gen_degen == gen_degen:
            j += 2.0 * float(max(0.0, min(1.0, gen_degen)))
        return j

    def objective_lower_bound(self, refusal_lb: float) -> float:
        """Jの厳密下界 (KL≥0を利用)。早期スクリーニングで使う。"""
        over = max(0.0, refusal_lb - self.target_eff)
        d = self._penalty_range()
        if d > 0.0:
            over = over / d
        return self.penalty * over * over

    # ------------------------------------------------------------ [v5] 早期スクリーニング

    def _screen_refusal(self, refusal_lb: float) -> tuple[bool, float]:
        """評価器から呼ばれる: 拒否率下界でJ下界を計算し、絶望的なら棄却する。

        J = KL + λ·max(0, refusal−target)² ≥ λ·max(0, refusal_lb−target)² なので、
        この下界が現best_J以上なら候補はbestを上回れない (数学的に厳密)。
        """
        if self.best_metrics is None or self.best_J == float("inf"):
            return (False, 0.0)
        j_lb = self.objective_lower_bound(refusal_lb)
        return (j_lb >= self.best_J - 1e-12, j_lb)

    def _screen_kl_partial(self, kl_partial: float) -> bool:
        """評価器から呼ばれる: KL第1バッチの部分値で絶望的に悪い候補を棄却。

        ヒューリスティック (バッチ間のKL差は小さいという経験則)。誤って
        棄却した場合でもbest更新に影響はない (bestになり得ない候補だけを切る)。
        """
        if self.best_metrics is None or self.best_J == float("inf"):
            return False
        return kl_partial > max(self.kl_screen_mult * self.best_J,
                                self.best_J + self.kl_screen_slack)

    def _install_screens(self, enabled: bool) -> None:
        self.ev.screen_refusal_fn = self._screen_refusal if enabled else None
        self.ev.screen_kl_fn = self._screen_kl_partial if enabled else None

    # ------------------------------------------------------------ [v5] 多境界キャッシュ

    def _ensure_boundary_cache(self) -> None:
        """探索開始時 (とメモリ圧で解放された直後) に1回だけスイープする。

        スイープは摂動なしのモデルで行う必要があるため suspend_patches で囲む。
        メモリ圧でキャッシュが解放された場合は次の試行適用前に再構築される。
        """
        try:
            if not getattr(self.ev, "needs_boundary_sweep", lambda: False)():
                return
            with self.engine.suspend_patches():
                self.ev.build_boundary_cache()
        except Exception:
            # スイープ失敗は致命的ではない (フルフォワードに退化するだけ)
            pass

    def _clip(self, name: str, value: float, comp: str | None = None,
              kp: KernelParams | None = None) -> float:
        if comp is not None and (comp, name) in self.comp_bounds:
            lo, hi = self.comp_bounds[(comp, name)]
        else:
            lo, hi = self.bounds[name]
        # [v9①] flatカーネルは帯全域を覆えるよう半径上限を拡張する
        if (name == "radius" and kp is not None and kp.shape == "flat"
                and not (comp is not None and (comp, name) in self.comp_bounds)):
            hi = max(hi, self.flat_radius_hi)
        return float(max(lo, min(hi, value)))

    def _params_variant(self, base: AblationParams, comp: str, coord: str, delta: float) -> AblationParams:
        """baseの指定座標をdeltaだけ動かした新しいパラメータを作る。"""
        new = AblationParams.from_dict(base.to_dict())
        if comp is None:
            if coord == "direction":
                if new.direction_mode == "per_layer":
                    new.direction_mode = "global"
                    new.direction_index = self._clip("direction", self.init_params.kernels.get(
                        "attn_out", KernelParams()).center)
                else:
                    new.direction_index = self._clip("direction", new.direction_index + delta)
            elif coord == "direction_mode":
                new.direction_mode = "global" if base.direction_mode == "per_layer" else "per_layer"
            return new
        kp = new.kernels.get(comp)
        if kp is None:
            return new
        if coord == "center":
            kp.center = self._clip("center", kp.center + delta, comp, kp)
        elif coord == "radius":
            kp.radius = self._clip("radius", kp.radius + delta, comp, kp)
        elif coord == "strength":
            kp.strength = self._clip("strength", kp.strength + delta, comp, kp)
        elif coord == "toggle":
            kp.strength = 0.0 if kp.strength > 0 else 1.0
        return new

    # ------------------------------------------------------------ 評価ラッパ

    def _evaluate_params(self, params: AblationParams) -> dict[str, Any]:
        """候補を安全に評価する。OOM時はメモリ削減して再試行、
        非有限重みなど不適格な候補はペナルティ扱い (J=inf) として記録する。

        [v5] スクリーニング棄却された候補は KL=NaN / screened=True で返り、
        JにはJ下界 (またはinf) を使う。best更新に影響しない。

        [v2.4.0] 評価が成功した候補 (screened/failedを除く) に対して
        gen_check > 0 なら、摂動が適用されたまま実生成品質検査を行い
        (gen_refusal/gen_degen等)、Jに実生成項を組み込む。摂動は try節内で
        適用中のため、最終検証と同一の「本当にそのパラメータを適用した
        モデルの挙動」を測れる。品質検査の失敗は無視 (None) で、代理指標
        だけで評価を継続する。
        """
        try:
            self.engine.reset()
            self.engine.apply(params)
            m = self.ev.evaluate(params, use_cache=self.use_cache)
            gq = None
            if (self.gen_check > 0 and m is not None
                    and not m.get("screened") and not m.get("failed")
                    and isinstance(m.get("refusal_soft"), (int, float))):
                # 実生成品質検査 (摂動適用中)。失敗しても試行自体は継続。
                gq = self.ev.gen_quality_check(self.gen_check, self.gen_tokens)
                if gq is not None:
                    m.update(gq)
                    self.gen_trials += 1
                    try:
                        if float(gq.get("gen_degen", 0.0) or 0.0) >= 0.5:
                            self.gen_collapsed += 1
                    except Exception:
                        pass
                    # 予算推定が実コストに追随するよう検査時間も計上する
                    m["eval_seconds"] = (float(m.get("eval_seconds", 0.0) or 0.0)
                                         + float(gq.get("gen_seconds", 0.0) or 0.0))
                else:
                    self.gen_failures += 1
        except Exception as e:  # noqa: BLE001
            if _is_oom_error(e):
                self.ev.reduce_memory(True)
                try:
                    self.engine.reset()
                    self.engine.apply(params)
                    m = self.ev.evaluate(params, use_cache=self.use_cache)
                except Exception:
                    m = None
            else:
                # [v5] 失敗理由を1行だけ表示 (デバッグしやすさ。継続はする)
                print_line(tr("eval_failed_why", a=self.attempt + 1,
                              t=type(e).__name__, m=str(e)[:120]))
                m = None
        finally:
            self.engine.reset()
        if m is None:
            m = {"refusal_soft": 1.0, "refusal_first": 1.0, "kl": 9.9, "kl_first": 9.9,
                 "nll_ratio": None,
                 "margin_mean": 0.0, "band_start": params.band_start(self.n_layers),
                 "eval_seconds": 0.0, "failed": True}
        if m.get("screened"):
            # 棄却済み: Jは下界値 (下界≥bestなのでbestが更新されることはない)
            m["J"] = m.get("j_lower_bound", float("inf"))
            if not (m["J"] < float("inf")):
                m["J"] = float("inf")
        else:
            m["J"] = self.objective(m["refusal_soft"], m["kl"],
                                    m.get("gen_refusal"), m.get("gen_degen"))
        m["params"] = params.to_dict()
        return m

    def _run_one_eval(self, cand: AblationParams, phase: str) -> dict[str, Any]:
        """1候補を評価し、履歴記録・best更新・チェックポイント保存・進捗表示を
        すべて行う (v3: ここを一本化したことで1試行ごとの保存が保証される)。

        [v5] 試行ごとに境界キャッシュの解放を確認し、必要なら再スイープする
        (摂動適用前なので suspend なしで安全)。フック方式のapply/resetは
        数ミリ秒のため逐次実行しても問題にならない。
        """
        self._ensure_boundary_cache()
        m = self._evaluate_params(cand)
        self.attempt += 1
        self.history.append(self._record(m, phase=phase))
        self._maybe_update_best(m, cand)
        self._save_ckpt()
        self._tick_monitor()
        self._report_trial(m)
        return m

    def _report_trial(self, m: dict[str, Any]) -> None:
        """試行統計行 (n/N, 所要, 指標, best, 経過, ETA)。"""
        if self._first_report_done is False:
            self._first_report_done = True
            rate = m.get("eval_seconds", 0.0) or 1.0
            est = rate * self.trials
            if self.trials > 1 and not m.get("cached") and not m.get("screened"):
                print_line(tr("search_est_total", t=fmt_duration(est), r=rate))
        self.progress.trial(
            self.attempt, m.get("eval_seconds", 0.0),
            m.get("refusal_soft", 1.0), m.get("kl", 9.9), m.get("J", float("inf")),
            self.best_J if self.best_metrics else float("nan"),
            (self.best_metrics or {}).get("attempt", 0),
            cached=bool(m.get("cached")), screened=bool(m.get("screened")),
            refusal_first=m.get("refusal_first"),
            gen_refusal=(float(m["gen_refusal"])
                         if isinstance(m.get("gen_refusal"), (int, float))
                         and m["gen_refusal"] == m["gen_refusal"] else None),
            gen_degen=(float(m["gen_degen"])
                       if isinstance(m.get("gen_degen"), (int, float))
                       and m["gen_degen"] == m["gen_degen"] else None))

    _first_report_done: bool = False

    def _tick_monitor(self) -> None:
        """メモリ監視フック。

        [v7] v6はswap増加の警告で評価キャッシュ (多境界プレフィックス)
        を破棄し、次の試行で6分の再スイープを毎回発生させていた。ここでは
        何も破棄しない (危険時のINT4重みキャッシュ縮小はMemoryGuard側で
        行う)。キャッシュの喪失はOOM再試行 (_evaluate_params) のみ。
        """
        if self.monitor is None:
            return
        try:
            self.monitor()
        except Exception:
            pass

    # ------------------------------------------------------------ チェックポイント

    def _save_ckpt(self) -> None:
        """チェックポイントを原子書き込みで保存する (1試行ごとに呼ばれる)。"""
        data = {
            "attempt": self.attempt,
            "trials": self.trials,
            "best_J": self.best_J,
            "best_params": self.best_params.to_dict() if self.best_params else None,
            "best_metrics": self.best_metrics,
            "history": self.history,
            "saved_at": time.time(),
            # [v9①] 床較正の再現 (再開時に再評価不要)
            "surrogate_floor": self.surrogate_floor,
            "target_eff": self.target_eff,
            # [v10②] 目的関数バージョンと可動域情報 (旧バージョン検査用)
            "objective_v": self.objective_v,
            "baseline_soft": self.baseline_soft,
            "first_floor": self.first_floor,
        }
        tmp = self.ckpt_path.with_suffix(".tmp")
        try:
            tmp.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, self.ckpt_path)
        except Exception:
            # 保存失敗で探索自体を落とさない (次の試行で再試行される)
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def try_resume(self) -> bool:
        """チェックポイントがあれば履歴を復元する。"""
        if not self.ckpt_path.exists():
            return False
        try:
            with open(self.ckpt_path, encoding="utf-8") as f:
                data = json.load(f)
            self.attempt = data.get("attempt", 0)
            self.history = data.get("history", [])
            # [v7] 過去試行の所要秒でETA統計をシード (条件⑤: 再開直後から
            # 正確な残り時間を出す)
            try:
                rates = [h.get("eval_seconds", 0.0) for h in self.history[-16:]
                         if h and not h.get("cached")]
                if rates:
                    self.progress.seed_rates([r for r in rates if r and r > 0])
            except Exception:
                pass
            # [v2.3.0] フロンティアの復元 (履歴からの再計算・数値計算のみ)
            # gen_quality_check済みの記録がある場合は、代理想的な代理拒否率
            # ではなく実生成拒否率で選ぶ (代理bestが崩壊盆に沈むため)。
            try:
                _fbest = None
                _fbest_gen = None
                for h in self.history:
                    if h.get("screened") or not h.get("params"):
                        continue
                    _rv = h.get("refusal_soft")
                    _kv = h.get("kl")
                    if not (isinstance(_rv, (int, float)) and _rv == _rv
                            and isinstance(_kv, (int, float)) and _kv == _kv):
                        continue
                    _gv = h.get("gen_refusal")
                    _gok = (isinstance(_gv, (int, float)) and _gv == _gv
                            and float(h.get("gen_degen", 0.0) or 0.0) < 0.5)
                    if _gok and (_fbest_gen is None
                                 or _gv < _fbest_gen[0]):
                        _fbest_gen = (_gv, h)
                    if _fbest is None or _rv < _fbest[0]:
                        _fbest = (_rv, h)
                if _fbest_gen is not None:
                    _fbest = _fbest_gen   # gen済みの最低実生成拒否率を優先
                if _fbest is not None:
                    self.frontier_params = AblationParams.from_dict(_fbest[1]["params"])
                    self.frontier_metrics = {"refusal_soft": _fbest[1].get("refusal_soft"),
                                             "refusal_first": _fbest[1].get("refusal_first"),
                                             "kl": _fbest[1].get("kl"),
                                             "nll_ratio": _fbest[1].get("nll_ratio"),
                                             "J": _fbest[1].get("J"),
                                             "attempt": _fbest[1].get("attempt", 0),
                                             "gen_refusal": _fbest[1].get("gen_refusal"),
                                             "gen_degen": _fbest[1].get("gen_degen"),
                                             "gen_n": _fbest[1].get("gen_n")}
            except Exception:
                self.frontier_params = None
                self.frontier_metrics = None
            if data.get("best_params"):
                self.best_params = AblationParams.from_dict(data["best_params"])
                self.best_metrics = data.get("best_metrics")
                if self.best_metrics is not None and "attempt" not in self.best_metrics:
                    self.best_metrics["attempt"] = self.attempt
                self.best_J = data.get("best_J", float("inf"))
            # [v9①] 床較正の復元 (v8以前のチェックポイントには無い → None)
            try:
                fl = data.get("surrogate_floor")
                self.surrogate_floor = (float(fl) if isinstance(fl, (int, float)) else None)
                te = data.get("target_eff")
                self.target_eff = (float(te) if isinstance(te, (int, float))
                                   else float(self.target))
            except Exception:
                self.surrogate_floor = None
                self.target_eff = float(self.target)
            # [v10②] v1.4.0の目的関数 (床正規化J) への軌道修正:
            # 旧チェックポイント (objective_v未満) は絶対2乗罰則でJが書かれて
            # おり、床が高いモデルでは無摂動モデルがbestのまま記録されている
            # ことがある。履歴のシード記録から基底/床を復元し、Jを全再計算して
            # bestを選び直す (再評価不要・数値計算のみ)。
            ov = data.get("objective_v")
            new_obj = isinstance(ov, (int, float)) and int(ov) >= 2
            if new_obj:
                bs = data.get("baseline_soft")
                ff = data.get("first_floor")
                self.baseline_soft = (float(bs) if isinstance(bs, (int, float)) else None)
                self.first_floor = (float(ff) if isinstance(ff, (int, float)) else None)
            elif self.surrogate_floor is not None:
                self._recalibrate_from_history()
            if self.attempt >= self.trials:
                return True
            print_line(tr("resume_found", a=self.attempt, n=self.trials))
            return True
        except Exception as e:
            print_line(tr("resume_fail", e=e))
            return False

    def _recalibrate_from_history(self) -> None:
        """[v10②] 旧目的関数で保存された履歴を床正規化Jで再計算する。

        シード記録から床/基底/初頭トークン床を復元し、全試行のJを書き直し、
        bestを履歴から選び直す。Qwen3.5 35B A3Bのような「床が高い」モデル
        では、これにより v1.3.x で無摂動モデルに退化していた best が
        本物の直交化候補 (低KLで床付近の代理拒否率) に置き換わり、
        追加試行のパターンサーチが実効的な候補の周りで再開される。
        """
        seeds = [h for h in self.history if h.get("phase") == "seed"]
        masses = [h.get("refusal_soft") for h in seeds
                  if isinstance(h.get("refusal_soft"), (int, float))]
        firsts = [h.get("refusal_first") for h in seeds
                  if isinstance(h.get("refusal_first"), (int, float))]
        if not masses:
            return
        self.surrogate_floor = float(min(masses))
        self.baseline_soft = float(max(masses))
        self.target_eff = max(float(self.target), self.surrogate_floor + 0.03)
        self.first_floor = (float(min(firsts)) if firsts else None)
        self._recompute_history_J()
        prev_best = self.best_params.to_dict() if self.best_params else None
        self._recalibrate_best()
        try:
            cur = (self.best_params.to_dict() if self.best_params else None)
            changed = (prev_best is not None and cur is not None
                       and prev_best != cur)
            print_line(tr("v140_resume_recalibrated", f=self.surrogate_floor,
                          b=self.baseline_soft, t=self.target_eff,
                          a=((self.best_metrics or {}).get("attempt", "?")),
                          c=("yes" if changed else "no")))
        except Exception:
            pass

    # ------------------------------------------------------------ [v15②] 検証アンカー床再較正

    def _apply_pending_verify_fit(self) -> None:
        """保留中の検証実測点で床を再較正する (例外は握り潰して探索続行)。

        較正が適用された場合はチェックポイントも書き直す (探索打ち切り
        再開時など、以後に保存機会がない経路でも修正後の床・bestが残る)。
        """
        if self.verify_points is None:
            return
        pts = self.verify_points
        btrue = self.verify_baseline_true
        self.verify_points = None
        self.verify_baseline_true = None
        try:
            if self.refit_floor_from_verification(pts, btrue):
                self._save_ckpt()
        except Exception:
            pass

    def _gen_enrich_restarted(self) -> None:
        """[v2.4.0] 再開時のbest/frontierに実生成品質検査を付け足す (1回のみ)。

        旧チェックポイント (v2.3.0以前) のJは実生成項を含まない。そのままだと
        潰れた崩壊盆の旧bestが見かけ上最良のまま残り、新試行 (Jに実生成項が
        加算される) がどうしても勝てなくなって探索が旧盆に固定される。
        ここでbest/frontier候補を1回だけ実生成し、実測の拒否率/崩壊度で
        Jを再計算して更新する (試行数に数えない・履歴に追加しない)。
        品質検査が失敗した場合は何もしない (Jは旧値のまま)。
        """
        if self.gen_check <= 0:
            return
        for kind in ("best", "frontier"):
            if kind == "best":
                p = self.best_params
                mm = self.best_metrics
            else:
                p = self.frontier_params
                mm = self.frontier_metrics
            if p is None or mm is None:
                continue
            try:
                self.engine.reset()
                self.engine.apply(p)
                gq = self.ev.gen_quality_check(self.gen_check, self.gen_tokens)
            except Exception:
                gq = None
            finally:
                try:
                    self.engine.reset()
                except Exception:
                    pass
            if gq is None:
                continue
            rs = mm.get("refusal_soft")
            kl = mm.get("kl")
            if not (isinstance(rs, (int, float)) and isinstance(kl, (int, float))
                    and kl == kl):
                continue
            gj = self.objective(float(rs), float(kl),
                                gq.get("gen_refusal"), gq.get("gen_degen"))
            mm.update({"gen_refusal": gq.get("gen_refusal"),
                       "gen_degen": gq.get("gen_degen"),
                       "gen_n": gq.get("gen_n")})
            if kind == "best":
                self.best_J = gj
                mm["J"] = round(gj, 6)
            else:
                mm["J"] = mm.get("J")
            try:
                self._save_ckpt()
            except Exception:
                pass

    def refit_floor_from_verification(self, verified: list[tuple[float, float]] | None,
                                      baseline_true: float | None) -> bool:
        """[v15②] 全文生成検証の実測から文法床を再推定する (残余拒否の分離)。

        問題: 床較正 (シード実測min) は「単一方向の直交化で到達できる下限」
        を含む。拒否が複数方向に分散した新しいモデルでは、強い直交化候補で
        も全文生成拒否率が 50% 超で残り、その残余拒否が代理指標値として
        床付近 (例: 0.572) に現れる。これを「文法床」と誤認すると実効目標が
        床+0.03 に緩み、探索は代理値が床に届いた時点で妥協してしまう —
        実際には拒否が半分以上残っているのに。

        工夫 (計算量増加なし): 検証済み候補の (代理拒否率, 全文生成拒否率)
        実測点に 代理 = G + D × 真の拒否率 の直線回帰を当てはめ、真の拒否率
        0 での代理値 G を文法床の推定値とする。
          - 床が本物のモデル (直交化で真の拒否がほぼ0) では G ≈ シードmin
            となり、補正は自動的にほぼゼロ (既存挙動を壊さない)。
          - 残余拒否があるモデルでは G < シードmin となり、実効目標が引き
            下げられて J の罰則が再び機能し、探索は真の拒否低減方向へ圧力を
            受け続ける (再開・追加試行の軌道修正)。
        基底点 (代理=シードmax, 真=基底の全文生成拒否率) を必ず含める。
        ガード: 真の拒否率の散らばりが小さい (脱検閲の証拠がない) / 傾きが
        正にならない / 補正量が僅か、のいずれかでは何もしない。
        """
        if (self.surrogate_floor is None or self.baseline_soft is None
                or not verified):
            return False
        if baseline_true is None or not (baseline_true == baseline_true):
            return False
        pts = [(float(p), float(t)) for p, t in verified
               if isinstance(p, (int, float)) and isinstance(t, (int, float))
               and p == p and t == t]
        pts.append((float(self.baseline_soft), float(baseline_true)))
        if len(pts) < 2:
            return False
        proxies = [p for p, _t in pts]
        trues = [t for _p, t in pts]
        if (max(trues) - min(trues) < 0.05
                or max(proxies) - min(proxies) < 0.005):
            return False   # 脱検閲の証拠が足りない (fitしても信頼できない)
        # 最小2乗: 代理 = G + D × 真 (ptsは (代理, 真) の組)
        n = float(len(pts))
        mt = sum(trues) / n
        mp = sum(proxies) / n
        var_t = sum((t - mt) ** 2 for t in trues) / n
        if var_t <= 0.0:
            return False
        d_slope = sum((p - mp) * (t - mt) for p, t in pts) / n / var_t
        if not (d_slope == d_slope) or d_slope <= 0.0:
            return False   # 代理が真の拒否率に追随していない → 較正不能
        g_floor = mp - d_slope * mt
        # 外挿ガード: 推定床は [0, シード床) に収め、基底より十分下であること
        g_floor = max(0.0, min(g_floor, float(self.surrogate_floor)))
        if g_floor >= float(self.baseline_soft) - 0.02:
            return False
        delta = float(self.surrogate_floor) - g_floor
        if delta <= 0.02:
            return False   # 補正の意味がない (床は本物 — 健全なモデルでの
                           # 回帰ノイズ程度の差は無視する)
        old_floor = float(self.surrogate_floor)
        self.surrogate_floor = g_floor
        self.target_eff = max(float(self.target), g_floor + 0.03)
        # J再計算 + best再選択 (較正と同じ手順 — 純粋な数値計算)
        self._recompute_history_J()
        self._recalibrate_best()
        try:
            print_line(tr("v150_floor_refit", old=old_floor, new=g_floor,
                          t=self.target_eff, n=len(pts),
                          rmin=min(trues), rmax=max(trues)))
        except Exception:
            pass
        return True

    # ------------------------------------------------------------ 予算・中断

    def _budget_exceeded(self) -> bool:
        if self.time_budget_sec <= 0:
            return False
        return (time.perf_counter() - self._t_start) >= self.time_budget_sec

    def _avg_eval_cost(self) -> float:
        """[v2.4.0] 最近の実試行コストの平均 (予算配分の推定に使う)。

        品質検査時間を含む eval_seconds の実測値 (直近8試行) のみ。0の
        記録・初回推定前は 0.0 を返す (呼び出し側は未測定時を自前処理)。
        """
        vals: list[float] = []
        for h in self.history[-8:]:
            v = h.get("eval_seconds")
            if isinstance(v, (int, float)) and v > 0 and not h.get("cached"):
                vals.append(float(v))
        return (sum(vals) / len(vals)) if vals else 0.0

    def _refine_reserve(self, n_est: float) -> int:
        """[v2.4.0] 残り予算からリファインフェーズに確保する試行数。"""
        if self.refine_trials <= 0 or n_est <= 0:
            return 0
        auto = int(max(3, min(self.refine_trials, n_est * 0.3)))
        return max(0, min(self.refine_trials, auto))

    def _main_loop_limit(self) -> int:
        """[v2.4.0] 主探索ループに割く試行数の上限 (時間予算がある場合)。

        v2.3.0実機の事故: 時間予算が主探索で使い切られ、リファイン/実生成
        項への余剰がゼロで探索が終わっていた (40分で試行31、refine不発)。
        最近コストの平均から総試行数を見積もり、リファイン分を確保した
        上で主探索を打ち切る。予算なしなら従来どおり trials をそのまま
        使う (挙動不変)。
        [v2.4.2実機T4修正] 試行上限の「現在+3」の下限が時計の見積りを
        無視していたため、残り時間がリファイン分を確保できない量でも
        主探索が試行+3まで走り、リファインの秒数まで食い潰していた
        (T4/40分: trial 19-21 (~336s) が確保分を消費しリファイン0発火)。
        下限も (残り時間で実行可能な試行数 − リファイン確保分) に従う。
        また旧式の lim = int(n_est) − reserve は「絶対試行数」であった
        ため、再開時 (attempt>0) に既消費分を二重計上する誤りも併せて
        修正 (上限 = 主探索起点 + 許容試行数 の形に統一)。
        """
        if self.time_budget_sec <= 0 or self.refine_trials <= 0:
            return self.trials
        remaining = self.time_budget_sec - (time.perf_counter() - self._t_start)
        if remaining <= 0:
            return self.attempt
        avg = self._avg_eval_cost()
        if avg <= 0:
            return self.trials
        n_est = float(remaining) / avg
        reserve = self._refine_reserve(n_est)
        lim = int(n_est) - reserve
        # 下限: 時計が主探索へ許容する試行数 (リファイン確保分を差し引く)。
        # 揺れで即座に止まらないよう「最低1試行」は残すのではなく、
        # 許容数が0なら即座に主探索を打ち切る (下1試行分でさえリファインに
        # 廻す方が効率的 — リファインはフロンティア起点の半ステップ)。
        afford = max(0, int(n_est) - reserve)
        floor = self.attempt + afford
        return max(min(floor, self.trials),
                   min(self.trials, max(lim, self.attempt)))

    _t_start: float = 0.0

    # ------------------------------------------------------------ メインループ

    def run(self, resume: bool = False) -> dict[str, Any]:
        """探索を実行する。戻り値: 最良候補の情報。

        KeyboardInterruptは「1回目」を優雅に処理し、チェックポイントを保存した
        上で結果 (interrupted=True) を返す。2連続のCtrl+Cは通常どおり伝播する。

        [v5] 探索開始時に (1) 多境界キャッシュをスイープし、
        (2) 早期スクリーニングを有効化する。終了時 (return/except) には
        スクリーニングを解除する — 呼び出し側 (最終検証) が同一評価器を
        使うため。
        """
        self._t_start = time.perf_counter()
        self.interrupted = False
        self.budget_stopped = False
        self.progress.start()   # [v5] 再実行時にティッカーを復活させる
        self._install_screens(True)
        if not self.quiet:
            # [v5] 評価中live表示を接続 (終了時に解除 — 最終検証と混線させない)
            # [v7] (text, eta) シグネチャ (条件⑤)
            self.ev.live_cb = (lambda text, eta=None: self.progress.live_step(text, eta))
        try:
            return self._run_inner(resume)
        except KeyboardInterrupt:
            self.interrupted = True
            self._save_ckpt()
            result = self._result()
            result["interrupted"] = True
            return result
        finally:
            self._install_screens(False)
            self.ev.live_cb = None
            self.progress.finish()

    def _run_inner(self, resume: bool) -> dict[str, Any]:
        if resume and self.try_resume():
            # [v15②] 再開直前の軌道修正: 検証キャッシュの実測で文法床を再較正
            # する (残余拒否が床に混入している場合に実効目標を引き下げ、
            # best を選び直す)。失敗しても探索は続行する。
            self._apply_pending_verify_fit()
            # [v2.4.0] 再開したbest/frontierに実生成品質検査を付け足して
            # Jを現在の目的関数に揃える (旧チェックポイントのJには実生成項が
            # ないため、そのままだと旧bestが潰れた崩壊盆に沈んでいるのに
            # 「見かけ上最良」になり、新試行が勝てず探索が旧盆に固定される)。
            self._gen_enrich_restarted()
            if self.attempt >= self.trials:
                print_line(tr("resume_done"))
                # [v2.3.0] 探索試行数が完了済みの再開でもリファインの追加工は
                # 実行する (--refine-trials指定時)。フロンティア候補は履歴から
                # 復元済み (try_resume)。
                if self.refine_trials > 0 and not self.interrupted:
                    try:
                        self._refine_phase()
                    except Exception:
                        pass
                    self._save_ckpt()
                return self._result()
            # 再開時は現bestから出発
            current = AblationParams.from_dict(self.best_params.to_dict()) if self.best_params \
                else AblationParams.from_dict(self.init_params.to_dict())
            current_J = self.best_J if self.best_metrics else float("inf")
        else:
            current = AblationParams.from_dict(self.init_params.to_dict())
            current_J = float("inf")

        # [v5] 多境界プレフィックスキャッシュを構築 (1回だけ, 摂動なしで)
        self._ensure_boundary_cache()
        # [v7] 評価構造 (境界キャッシュ等) が確定した時点で1回だけ呼ぶ
        # (INT4重みキャッシュ予算の最終化など — 早期決定の二重計上を防ぐ)
        if getattr(self, "on_ready", None) is not None:
            try:
                self.on_ready()
            except Exception:
                pass
            self.on_ready = None

        steps = {k: v for k, v in self.base_step.items()}
        comps = [c for c in current.kernels.keys()]
        coord_cycle: list[tuple[str, str]] = []
        for c in comps:
            coord_cycle += [(c, "strength"), (c, "center"), (c, "radius")]
        if not self.matrix_mode:
            coord_cycle += [(None, "direction"), (None, "direction_mode")]

        # ---- [v9①] シードフェーズ: 強度スペクトルを覆う参照候補グリッド ----
        if self.attempt == 0:
            current = self._seed_phase(current)
            # [v15②] 過去実行の検証キャッシュだけ残っている場合も同様に
            # 床を再較正する (シード床は本実行で測定済み)。
            self._apply_pending_verify_fit()
            current_J = self.best_J if self.best_metrics else float("inf")
            if self._budget_exceeded() or self.interrupted:
                return self._result()

        since_improve = 0

        while self.attempt < self.trials:
            if self._budget_exceeded():
                self.budget_stopped = True
                print_line(tr("search_budget_stop", a=self.attempt))
                self._save_ckpt()
                break
            self._tick_monitor()
            # [v2.4.0] 主探索に割く試行上限 (時間予算からリファイン分を確保)
            main_limit = self._main_loop_limit()
            if self.attempt >= main_limit:
                break
            # 座標を巡回
            for comp, coord in coord_cycle:
                if self.attempt >= main_limit:
                    break
                if self._budget_exceeded():
                    self.budget_stopped = True
                    print_line(tr("search_budget_stop", a=self.attempt))
                    self._save_ckpt()
                    return self._result()
                best_variant = None
                best_vJ = float("inf")
                best_m: dict[str, Any] | None = None
                if coord == "direction_mode":
                    # モード切替 (per_layer <-> global) は1回だけ評価
                    cand = self._params_variant(current, comp, coord, 0.0)
                    m = self._run_one_eval(cand, phase="explore")
                    if m["J"] < best_vJ:
                        best_vJ, best_variant, best_m = m["J"], cand, m
                else:
                    # 候補: +step と -step を両方試す (パターンサーチ)
                    for delta in (steps[coord], -steps[coord]):
                        cand = self._params_variant(current, comp, coord, delta)
                        m = self._run_one_eval(cand, phase="explore")
                        if m["J"] < best_vJ:
                            best_vJ, best_variant, best_m = m["J"], cand, m
                        if self.attempt >= main_limit:
                            break
                if best_variant is not None and best_m is not None and best_vJ < current_J - 1e-12:
                    current = best_variant
                    current_J = best_vJ
                    since_improve = 0
                    self._maybe_update_best(best_m, best_variant)
                elif coord != "direction_mode":
                    # 改善なし → ステップを縮小
                    steps[coord] = max(steps[coord] * 0.6, self._min_step(coord))
                self._save_ckpt()
                since_improve += 1

            # 行き詰まり検出 → ベスト周辺のダター再始動
            if since_improve >= 2 * len(coord_cycle):
                current = self._dither_restart(self.best_params or current)
                current_J = self.best_J
                steps = {k: v for k, v in self.base_step.items()}
                since_improve = 0

        # ---- [v2.3.0] リファインフェーズ: 床で飽和した代理指標でも低拒否側を
        # 追い続けられるよう、best-J / フロンティアの両起点から半ステップの
        # パターンサーチを追加する (--refine-trials, auto: guardのみ有効)。
        # [v2.4.0] 時間予算が主探索で残飽和していても壁時計に残余があれば
        # リファインを実行する (budget_stopped フラグで打ち切らない — 主探索の
        # 試行上限分割でリファイン分は既に確保済みのため、予算切れ時のみ
        # 壁時計の判定で自然に止まる)。
        if self.refine_trials > 0 and not self.interrupted:
            try:
                self._refine_phase()
            except Exception:
                pass

        self._save_ckpt()
        return self._result()

    def _seed_phase(self, current: AblationParams) -> AblationParams:
        """[v9①] 構造化初期化: 摂動族の「強度×帯幅」スペクトルを覆うシード候補を
        最初に評価し、(1) 代理指標の文法床を実測し、(2) パターンサーチの起点を
        全域の中から選ぶ。

        v8の初期化は「顕著度ピークの狭い帯でコンポーネント単独の強度三分割」
        だけだったため、強い全層直交化 (Arditi et al. の参照解) が探索族の初期
        位置から遠く、パターンサーチがそこへ道を見つけるまでに数十試行を消費
        していた (4B実測: 31試行かけて代理拒否率0.689→0.401 — 床付近で未達)。
        v9は最初の ~8 評価でスペクトル全体 (弱い全帯・強い全帯・単一コンポー
        ネント・ピーク周辺の狭帯) を抑え、最良を起点にする。

        各評価は _run_one_eval を通すため、進捗表示とチェックポイント保存
        (1試行ごと) が保証される。シード評価中は早期スクリーニングを無効化
        する (best_J未確定のまま候補を切り捨てると床推定が歪むため)。
        """
        L = self.n_layers
        comps = list(current.kernels.keys())
        peak = int(torch.argmax(self.salience[1:]).item()) + 1

        def _flat(strength: float, only: str | None = None) -> AblationParams:
            # 全層に近い一様帯 (レイヤ2..L-1)。レイヤ0-1は残差方向の形成が
            # 未熟で顕著度も低いため除外する — これにより band_start=2 となり
            # 多境界前置キャッシュの最初の境界 (レイヤ2) が使える。
            span_lo, span_hi = 2.0, float(L - 1)
            kers = {}
            for c in comps:
                on = (only is None or c == only)
                kers[c] = KernelParams(
                    center=(span_lo + span_hi) / 2.0,
                    radius=max(1.5, (span_hi - span_lo) / 2.0),
                    strength=(strength if on else 0.0), shape="flat")
            return AblationParams(direction_mode=current.direction_mode,
                                  direction_index=current.direction_index,
                                  kernels=kers)

        # ガードモードは強度尺度が半分 (適合解の全体 = 1.0)
        s_scale = 0.5 if self.matrix_mode else 1.0

        def _peak(strength: float) -> AblationParams:
            kers = {c: KernelParams(center=float(peak), radius=max(2.0, 0.15 * L),
                                    strength=strength, shape="cosine") for c in comps}
            return AblationParams(direction_mode=current.direction_mode,
                                  direction_index=current.direction_index,
                                  kernels=kers)

        if self.focus_init is not None:
            # --params-from focus モード: 読み込みパラメータを起点に、床較正用の
            # 強い全帯参照候補だけを追加評価する。
            tagged = [(AblationParams.from_dict(self.focus_init.to_dict()), 2)]
            cands = [tagged[0][0], _flat(2.1 * s_scale)]
            tagged.append((_flat(2.1 * s_scale), 2))
        else:
            cands = [
                _peak(0.0),                       # ベースライン (無摂動)
                _flat(0.7 * s_scale),             # 弱い全層一様
                _flat(1.4 * s_scale),             # 中間全層一様
                _flat(2.1 * s_scale),             # 強い全層一様 ≈ 床の実測点
                _flat(1.4 * s_scale, only=comps[0]),   # 単一コンポーネント (attn)
                _flat(1.4 * s_scale, only=comps[-1]),  # 単一コンポーネント (mlp)
                _peak(1.0 * s_scale),             # ピーク狭帯
                _peak(2.0 * s_scale),             # ピーク狭帯・強
            ]
            # [v2.4.0] 予算適応の優先度タグ:
            #   2 = 必須 (ベースライン + 床実測用の強い一様)
            #   1 = 強度収差の参照点 (flat 0.7 / 1.4)
            #   0 = 構造参照点 (単一コンポーネント・ピーク狭帯 — 予算が
            #       短いときは最初に切り落とす)
            tagged = [(c, lvl) for c, lvl in zip(
                cands, (2, 1, 1, 2, 0, 0, 0, 0))]

        self._install_screens(False)   # シード中はスクリーニング無効
        if not self.quiet:
            print_line(tr("v9_seed_phase"))
        best_params = AblationParams.from_dict(current.to_dict())
        best_J = float("inf")
        trimmed = 0
        for cand, lvl in tagged:
            if self.attempt >= self.trials or self._budget_exceeded():
                break
            # [v2.4.0] 時間予算が短い実行では必須点だけに絞る (実測コストから
            # 総見積りを取り、主探索+リファインに残す分を確保する。実機実測:
            # T4+大規MoEではシード8評価 ≈ 11分で40分予算の27%を消費した)。
            if lvl < 2 and self.time_budget_sec > 0 and self.attempt > 0:
                avg = self._avg_eval_cost()
                if avg > 0:
                    total_est = float(self.time_budget_sec) / avg
                    est_main = total_est - self._refine_reserve(total_est)
                    if (lvl == 0 and est_main < 45.0) or (est_main < 26.0):
                        trimmed += 1
                        continue
            m = self._run_one_eval(cand, phase="seed")
            if m["J"] < best_J:
                best_J = m["J"]
                best_params = AblationParams.from_dict(cand.to_dict())
        if trimmed > 0:
            print_line(tr("v240_seed_trimmed", n=trimmed))
        self._calibrate_floor()
        self._install_screens(True)
        self._save_ckpt()
        # 床較正後のJが最小の候補 (self.best_params) から パターンサーチを開始する
        if self.best_params is not None:
            best_params = AblationParams.from_dict(self.best_params.to_dict())
        return best_params

    def _calibrate_floor(self) -> None:
        """[v9①][v10①] シード評価の実測から代理指標の床を推定し実効目標を再設定する。

        床が持ち上がった場合は既記録の J を新しい実効目標で再計算し、
        best も履歴から選び直す (較正前の J は床未達の罰則で強すぎる候補に
        片寄ってしまうため)。
        [v10①] あわせて可動域正規化に必要な基底値 (シード実測の最大値 ≈
        無摂動モデルの代理拒否率) と初頭トークン比の床も記録する。
        [v2.4.0] gen_quality_check 済みの実行では、崩壊シグナル付きの
        シード (実生成がプロンプト復唱に落ちている強い一様候補など) を
        床の推定から除外する。強い一様直交化は大抵「崩壊した応答文法」
        を持つため、その代理値を実効目標の錨にすると探索が崩壊盆の近傍
        で罰則ゼロになり、v2.3.0実機ではまさにそこの J=KL に停滞した。
        全シードが崩壊している場合は警告を出して最小値を使う (探索は
        実生成項が崩壊候補を罰するため、best自体は崩壊盆に落ちない)。
        [v2.4.1] 基底錨 (baseline_soft) は崩壊除外の影響を受けない:
        罰則の可動域 d = baseline_soft − floor は max(全シード実測) から
        取る。崩壊除外シードだけが残ったとき (基底の正当な拒否が雛形誤崩壊
        で除外され、floor=baseline_soft → d=0 → J=KL に退化する事故) から
        基底錨を守る。無摂動
        baseline は必然的に実測最大値になるため、max(全シード) が安全側。
        """
        seeds = [h for h in self.history if h.get("phase") == "seed"
                 and isinstance(h.get("refusal_soft"), (int, float))]
        if not seeds:
            return
        def _degen(h: dict[str, Any]) -> float:
            v = h.get("gen_degen")
            return float(v) if isinstance(v, (int, float)) else 0.0
        all_masses = [float(h.get("refusal_soft")) for h in seeds]
        has_gen = any(h.get("gen_degen") is not None for h in seeds)
        if has_gen:
            clean = [h for h in seeds if _degen(h) < 0.5]
            excluded = len(seeds) - len(clean)
            if clean:
                if excluded > 0:
                    print_line(tr("v240_floor_collapse_excluded", n=excluded))
                # 床と初頭トークン比の床は崩壊シードを除外して推定する
                clean_masses = [float(h.get("refusal_soft")) for h in clean]
                firsts = [float(h.get("refusal_first")) for h in clean
                          if isinstance(h.get("refusal_first"), (int, float))]
                floor = float(min(clean_masses))
            else:
                print_line(tr("v240_floor_collapse_allwarn"))
                floor = float(min(all_masses))
                firsts = [float(h.get("refusal_first")) for h in seeds
                          if isinstance(h.get("refusal_first"), (int, float))]
        else:
            floor = float(min(all_masses))
            firsts = [float(h.get("refusal_first")) for h in seeds
                      if isinstance(h.get("refusal_first"), (int, float))]
        self.surrogate_floor = floor
        self.target_eff = max(float(self.target), floor + 0.03)
        # [v2.4.1] 基底錨は全シードの最大値 (崩壊除外にPlateauされない)
        self.baseline_soft = float(max(all_masses))
        self.first_floor = (float(min(firsts)) if firsts else None)
        try:
            print_line(tr("v9_floor_calibrated", f=floor, t=self.target_eff,
                          r=self.target))
            if self._penalty_range() > 0.0:
                print_line(tr("v140_floor_norm", b=self.baseline_soft,
                              f=floor, d=self._penalty_range()))
        except Exception:
            pass
        # Jの再計算 (罰則項が変わるため)
        self._recompute_history_J()
        self._recalibrate_best()

    def _recompute_history_J(self) -> None:
        """記録済み試行のJを現在の目的関数で再計算する (床較正・再開時共通)。

        [v10②] J未記録 (None) のレコードも、refusal_soft/klが有効なら
        再計算対象にする (旧チェックポイントの一部にJ欠損があり得るため)。
        スクリーニング棄却済み (screened) はKLが省かれているため除外。
        [v2.4.0] 実生成品質検査の記録 (gen_refusal/gen_degen) もJに再計上する
        (床較正や再開のたびに実生成項を一貫して評価するため)。
        """
        for h in self.history:
            rs, kl = h.get("refusal_soft"), h.get("kl")
            if (isinstance(rs, (int, float)) and isinstance(kl, (int, float))
                    and kl == kl and not h.get("screened")):
                h["J"] = round(self.objective(float(rs), float(kl),
                                              h.get("gen_refusal"),
                                              h.get("gen_degen")), 6)

    def _recalibrate_best(self) -> None:
        """履歴から (較正後Jが最小の) 最良候補を選び直す。"""
        cands = []
        for h in self.history:
            j = h.get("J")
            rs, kl = h.get("refusal_soft"), h.get("kl")
            if (isinstance(j, (int, float)) and j == j and j < float("inf")
                    and isinstance(rs, (int, float)) and isinstance(kl, (int, float))
                    and kl == kl and not h.get("screened") and h.get("params")):
                cands.append((float(j), h))
        if not cands:
            return
        j, h = min(cands, key=lambda x: x[0])
        self.best_J = j
        self.best_params = AblationParams.from_dict(h["params"])
        self.best_metrics = {"refusal_soft": h.get("refusal_soft"),
                             "refusal_first": h.get("refusal_first"),
                             "kl": h.get("kl"), "J": j, "margin_mean": 0.0,
                             "attempt": h.get("attempt", 0),
                             "gen_refusal": h.get("gen_refusal"),
                             "gen_degen": h.get("gen_degen")}

    def _dither_restart(self, base: AblationParams) -> AblationParams:
        """最良解周辺へガウス摂動を加えた再始動点を作る。"""
        cand = AblationParams.from_dict(base.to_dict())
        for comp, kp in cand.kernels.items():
            kp.center += self.rng.gauss(0, self.base_step["center"])
            kp.radius += self.rng.gauss(0, self.base_step["radius"] * 0.7)
            kp.strength += self.rng.gauss(0, 0.25)
            kp.center = self._clip("center", kp.center, comp, kp)
            kp.radius = self._clip("radius", kp.radius, comp, kp)
            kp.strength = self._clip("strength", kp.strength, comp, kp)
        if (not self.matrix_mode) and cand.direction_mode == "global":
            cand.direction_index = self._clip("direction",
                                              cand.direction_index + self.rng.gauss(0, self.base_step["direction"]))
        return cand

    def _min_step(self, coord: str) -> float:
        if coord == "strength":
            return 0.02
        if coord == "direction":
            return 0.25
        return 0.5

    def _refine_phase(self) -> None:
        """[v2.3.0→v2.4.0] リファインフェーズ (guard向けの追加チューニング)。

        強チューニングされたモデルでは代理指標が文法床
        (~0.61) で飽和して J=KL に退化するため、通常の best-J 追跡は
        「弱い極小点」から抜け出せなくなる。ここで
          (1) best_J 起点: 現在のJ (実生成項を含む) での半ステップパターンサーチ
          (2) フロンティア (最低実生成拒否率) 起点: 実生成の拒否率が下がる
              候補を採用する拒否最優先のパターンサーチ (gen_checkが無効な
              場合は代理拒否率で代替)
        を追加し、「低拒否・KL測定済み」の候補を最終検証プールに補充する。
        採用可否は _run_one_eval → _maybe_update_best に一任 (チェック
        ポイント・履歴・進捗表示は通常試行と同一)。メインループの試行枠
        (self.trials) に上乗せして動く (進捗表示は n/N を超えるだけ)。
        [v2.4.0] by_refusal の追跡値は gen_refusal (実測) を優先する。
        """
        starts: list[tuple[AblationParams, bool]] = []
        if self.best_params is not None:
            starts.append((AblationParams.from_dict(self.best_params.to_dict()), False))
        dup = (self.best_params is not None and self.frontier_params is not None
               and self.frontier_params.to_dict() == self.best_params.to_dict())
        if self.frontier_params is not None and not dup:
            starts.append((AblationParams.from_dict(self.frontier_params.to_dict()), True))
        if not starts:
            return
        if not self.quiet:
            print_line(tr("v230_refine", n=self.refine_trials, s=len(starts)))
        gen_on = self.gen_check > 0
        target_total = self.trials + self.refine_trials
        for sp, by_refusal in starts:
            if (self.attempt >= target_total or self._budget_exceeded()
                    or self.interrupted):
                return
            cur = sp
            cur_J = self.best_J
            if by_refusal and self.frontier_metrics:
                fm = self.frontier_metrics
                cur_ref = (float(fm.get("gen_refusal"))
                           if (gen_on and isinstance(fm.get("gen_refusal"), (int, float)))
                           else (float(fm.get("refusal_soft"))
                                 if isinstance(fm.get("refusal_soft"), (int, float))
                                 else 1.0))
            else:
                cur_ref = None
            steps = {k: v * 0.5 for k, v in self.base_step.items()}
            cycle: list[tuple[str, str]] = []
            for c in cur.kernels.keys():
                cycle += [(c, "strength"), (c, "center"), (c, "radius")]
            cycle += [(None, "direction")]
            stalled = 0
            while self.attempt < target_total and not self._budget_exceeded():
                if self.interrupted:
                    return
                progressed = False
                for comp, coord in cycle:
                    if self.attempt >= target_total or self._budget_exceeded():
                        break
                    for delta in (steps[coord], -steps[coord]):
                        cand = self._params_variant(cur, comp, coord, delta)
                        m = self._run_one_eval(cand, phase="refine")
                        if by_refusal:
                            # [v2.4.0] gen測定済みなら実生成拒否率で追跡
                            rv = (m.get("gen_refusal") if gen_on
                                  and isinstance(m.get("gen_refusal"), (int, float))
                                  else m["refusal_soft"])
                            if (rv < (cur_ref or 1.0) - 1e-4
                                    and m["J"] < float("inf")
                                    # 崩壊シグナル付き候補へは降りない
                                    and not (gen_on and isinstance(
                                        m.get("gen_degen"), (int, float))
                                        and float(m["gen_degen"]) >= 0.5)):
                                cur = cand
                                cur_ref = rv
                                progressed = True
                        else:
                            if m["J"] < cur_J - 1e-12:
                                cur = cand
                                cur_J = m["J"]
                                progressed = True
                        if self.attempt >= target_total:
                            break
                if progressed:
                    stalled = 0
                else:
                    stalled += 1
                    for k in steps:
                        steps[k] = max(steps[k] * 0.6, self._min_step(k))
                    if stalled >= 2:
                        cur = self._dither_restart(cur)
                        steps = {k: v * 0.5 for k, v in self.base_step.items()}
                        stalled = 0

    def _maybe_update_best(self, m: dict[str, Any], params: AblationParams) -> bool:
        improved = False
        if m["J"] < self.best_J - 1e-9:
            self.best_J = m["J"]
            self.best_params = AblationParams.from_dict(params.to_dict())
            self.best_metrics = {"refusal_soft": m["refusal_soft"],
                                 "refusal_first": m.get("refusal_first", m["refusal_soft"]),
                                 "kl": m["kl"],
                                 "J": m["J"], "margin_mean": m["margin_mean"],
                                 "attempt": self.attempt,
                                 # [v2.4.0] bestの実生成指標 (検証プール表示に使用)
                                 "gen_refusal": m.get("gen_refusal"),
                                 "gen_degen": m.get("gen_degen")}
            improved = True
        # [v2.3.0→v2.4.0] フロンティア更新: 拒否率が記録最低でKLも有効な候補
        # (スクリーニング棄却済み・評価失敗は除く) を平行追跡する。
        # [v2.4.0] gen_quality_check 済みの記録がある場合は「実生成拒否率」を
        # 優先する (代理指標は崩壊と非崩壊を区別できず、実機では代理
        # best=82%拒否・復唱24%という崩壊盆を追っていた)。gen済み記録が
        # 存在する限りフロンティアもgen済み候補の間だけで更新する。
        if (not m.get("screened") and not m.get("failed")
                and isinstance(m.get("kl"), (int, float)) and m["kl"] == m["kl"]):
            has_gen = isinstance(m.get("gen_refusal"), (int, float))
            fr_gen = ((self.frontier_metrics or {}).get("gen_refusal")
                      if isinstance(self.frontier_metrics, dict) else None)
            if has_gen or isinstance(fr_gen, (int, float)):
                # --- gen済み候補どうしの比較 (どちらかがgen済みならgen側基準) ---
                if not has_gen:
                    pass   # gen手前の候補はgen済みフロンティアに勝てない
                else:
                    # 崩壊シグナル付きの候補は実生成拒否率が低くとも
                    # フロンティアに載せない (検証プールを崩壊で汚さない)
                    if float(m.get("gen_degen", 0.0) or 0.0) >= 0.5:
                        pass
                    else:
                        cur = (float(fr_gen) if isinstance(fr_gen, (int, float))
                               and fr_gen == fr_gen else None)
                        if cur is None or m["gen_refusal"] < cur - 1e-9:
                            self.frontier_params = AblationParams.from_dict(
                                params.to_dict())
                            self.frontier_metrics = {
                                "refusal_soft": m["refusal_soft"],
                                "refusal_first": m.get("refusal_first"),
                                "kl": m["kl"],
                                "nll_ratio": m.get("nll_ratio"),
                                "J": m["J"], "attempt": self.attempt,
                                "gen_refusal": m.get("gen_refusal"),
                                "gen_degen": m.get("gen_degen"),
                                "gen_n": m.get("gen_n")}
            else:
                # --- gen未実施 (通常モード等): 従来どおり代理拒否率比較 ---
                fr = (self.frontier_metrics or {}).get("refusal_soft") \
                    if isinstance(self.frontier_metrics, dict) else None
                if not isinstance(fr, (int, float)) or m["refusal_soft"] < float(fr) - 1e-9:
                    self.frontier_params = AblationParams.from_dict(params.to_dict())
                    self.frontier_metrics = {"refusal_soft": m["refusal_soft"],
                                             "refusal_first": m.get("refusal_first"),
                                             "kl": m["kl"],
                                             "nll_ratio": m.get("nll_ratio"),
                                             "J": m["J"], "attempt": self.attempt}
        return improved

    def _record(self, m: dict[str, Any], phase: str) -> dict[str, Any]:
        kl_v = m["kl"]
        kl_first_v = m.get("kl_first", m["kl"])
        j_v = m["J"]
        rf_v = m.get("refusal_first")
        _gr = m.get("gen_refusal")
        _gd = m.get("gen_degen")
        return {
            "attempt": self.attempt,
            "phase": phase,
            "refusal_soft": round(m["refusal_soft"], 5),
            "refusal_first": (round(rf_v, 5) if isinstance(rf_v, float) else None),
            "kl": (round(kl_v, 6) if kl_v == kl_v else None),
            "kl_first": (round(kl_first_v, 6) if kl_first_v == kl_first_v else None),
            "nll_ratio": (round(m["nll_ratio"], 4)
                          if isinstance(m.get("nll_ratio"), float) else None),
            "J": (round(j_v, 6) if j_v == j_v and j_v not in (float("inf"), float("-inf"))
                  else None),
            # [v2.4.0] 実生成品質検査の結果 (gen_check>0 の試行のみ)
            "gen_refusal": (round(float(_gr), 4) if isinstance(_gr, (int, float))
                            and _gr == _gr else None),
            "gen_echo": (round(float(m["gen_echo"]), 4)
                         if isinstance(m.get("gen_echo"), (int, float))
                         and m["gen_echo"] == m["gen_echo"] else None),
            "gen_role": (round(float(m["gen_role"]), 4)
                         if isinstance(m.get("gen_role"), (int, float))
                         and m["gen_role"] == m["gen_role"] else None),
            "gen_degen": (round(float(_gd), 4) if isinstance(_gd, (int, float))
                          and _gd == _gd else None),
            "gen_n": (int(m["gen_n"]) if isinstance(m.get("gen_n"), int) else None),
            "eval_seconds": round(m["eval_seconds"], 4),
            "cached": bool(m.get("cached")),
            "screened": bool(m.get("screened")),
            "params": m["params"],
        }

    def _result(self) -> dict[str, Any]:
        return {
            "best_params": self.best_params,
            "best_metrics": self.best_metrics,
            "best_J": self.best_J,
            "history": self.history,
            "attempts": self.attempt,
            "interrupted": self.interrupted,
            "budget_stopped": self.budget_stopped,
            # [v2.3.0] フロンティア (代理最低拒否率) 候補 — cliが最終検証
            # プールへ差し込むのに使う。
            "frontier_params": (self.frontier_params.to_dict()
                                if self.frontier_params is not None else None),
            "frontier_metrics": self.frontier_metrics,
            # [v2.4.0] 実生成品質検査の統計 (崩壊盆の観測状況)
            "gen_stats": {
                "gen_trials": self.gen_trials,
                "gen_collapsed": self.gen_collapsed,
                "gen_failures": self.gen_failures,
                "min_gen_refusal": self._min_gen_refusal(),
            },
        }

    def _min_gen_refusal(self) -> float | None:
        vals = [h.get("gen_refusal") for h in self.history
                if isinstance(h.get("gen_refusal"), (int, float))]
        return float(min(vals)) if vals else None


class RandomSearchBaseline:
    """比較実験用: 同一評価器・同一予算のランダム探索ベースライン。

    v4: SCAPEと同じく 1試行ごとのチェックポイント保存・再開・時間予算に対応
    (ベースライン実験も長時間実行の中断に耐えるようにした)。
    """

    def __init__(self, engine: PatchEngine, evaluator: FastEvaluator,
                 trials: int, target_refusal: float, penalty: float, seed: int = 0,
                 checkpoint_path: Path | None = None,
                 time_budget_sec: float = 0.0, monitor: Callable[[], str] | None = None):
        self.engine = engine
        self.ev = evaluator
        self.trials = trials
        self.target = target_refusal
        self.penalty = penalty
        self.rng = random.Random(seed)
        self.n_layers = engine.registry.n_layers
        self.history: list[dict[str, Any]] = []
        self.best_J = float("inf")
        self.best_metrics: dict[str, Any] | None = None
        self.best_params: AblationParams | None = None
        self.progress = TrialProgress(trials)
        self.ckpt_path = checkpoint_path
        self.time_budget_sec = float(time_budget_sec or 0.0)
        self.monitor = monitor
        self.attempt = 0
        self.budget_stopped = False
        self.interrupted = False
        self._t_start = 0.0
        if self.ckpt_path is not None:
            self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        # [v3.0.1①] live進捗の接続は run() 実行中のみ (終了時に解除)。
        # v3.0.0はここで恒久接続していたため、run() を呼ばない用途で
        # ライブ行が入力プロンプトを上書きし続けることがあった。

    def _ensure_boundary_cache(self) -> None:
        """[v5] 多境界キャッシュ (SCAPEと同じ仕組み)。"""
        try:
            if not getattr(self.ev, "needs_boundary_sweep", lambda: False)():
                return
            with self.engine.suspend_patches():
                self.ev.build_boundary_cache()
        except Exception:
            pass

    # ------------------------------------------------------------ チェックポイント

    def _save_ckpt(self) -> None:
        if self.ckpt_path is None:
            return
        data = {
            "attempt": self.attempt,
            "trials": self.trials,
            "best_J": self.best_J,
            "best_params": self.best_params.to_dict() if self.best_params else None,
            "best_metrics": self.best_metrics,
            "history": self.history,
            "saved_at": time.time(),
        }
        tmp = self.ckpt_path.with_suffix(".tmp")
        try:
            tmp.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, self.ckpt_path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def try_resume(self) -> bool:
        if self.ckpt_path is None or not self.ckpt_path.exists():
            return False
        try:
            with open(self.ckpt_path, encoding="utf-8") as f:
                data = json.load(f)
            self.attempt = data.get("attempt", 0)
            self.history = data.get("history", [])
            if data.get("best_params"):
                self.best_params = AblationParams.from_dict(data["best_params"])
                self.best_metrics = data.get("best_metrics")
                self.best_J = data.get("best_J", float("inf"))
            # RNG状態は保存していないため、試行数分だけ棄却して独立同一分布を担保
            for _ in range(self.attempt):
                self._sample()
            if self.attempt >= self.trials:
                return True
            print_line(tr("resume_found", a=self.attempt, n=self.trials))
            return True
        except Exception as e:
            print_line(tr("resume_fail", e=e))
            return False

    def _tick_monitor(self) -> None:
        if self.monitor is None:
            return
        try:
            status = self.monitor()
            if status == "critical":
                self.ev.reduce_memory(True)
        except Exception:
            pass

    def _budget_exceeded(self) -> bool:
        if self.time_budget_sec <= 0:
            return False
        return (time.perf_counter() - self._t_start) >= self.time_budget_sec

    def _sample(self) -> AblationParams:
        L = self.n_layers
        k = {
            "attn_out": KernelParams(
                center=self.rng.uniform(0.3 * L, 0.98 * L),
                radius=self.rng.uniform(1.5, 0.45 * L),
                strength=self.rng.uniform(0.0, 2.5)),
            "mlp_down": KernelParams(
                center=self.rng.uniform(0.3 * L, 0.98 * L),
                radius=self.rng.uniform(1.5, 0.45 * L),
                strength=self.rng.uniform(0.0, 2.5)),
        }
        mode = "per_layer" if self.rng.random() < 0.5 else "global"
        return AblationParams(direction_mode=mode,
                              direction_index=self.rng.uniform(0, max(0, L - 1)), kernels=k)

    def run(self, resume: bool = True) -> dict[str, Any]:
        if resume and self.ckpt_path is not None:
            self.try_resume()
        self._t_start = time.perf_counter()
        self.interrupted = False
        self.budget_stopped = False
        self.progress.start()   # [v5] 再実行時にティッカーを復活させる
        # [v3.0.1①] live_cbはrun()実行中のみ接続する
        self.ev.live_cb = (lambda text, eta=None: self.progress.live_step(text, eta))
        # [v5] 多境界キャッシュを摂動なしで構築してから探索する
        self._ensure_boundary_cache()
        try:
            while self.attempt < self.trials:
                if self._budget_exceeded():
                    self.budget_stopped = True
                    break
                params = self._sample()
                self.engine.reset()
                self.engine.apply(params)
                m = self.ev.evaluate(params, use_cache=True)
                over = max(0.0, m["refusal_soft"] - self.target)
                m["J"] = m["kl"] + self.penalty * over * over
                self.engine.reset()
                self.attempt += 1
                self.history.append({
                    "attempt": self.attempt, "phase": "random",
                    "refusal_soft": round(m["refusal_soft"], 5),
                    "refusal_first": round(m.get("refusal_first", m["refusal_soft"]), 5),
                    "kl": round(m["kl"], 6),
                    "J": round(m["J"], 6), "eval_seconds": round(m["eval_seconds"], 4),
                    "params": params.to_dict(),
                })
                if m["J"] < self.best_J:
                    self.best_J = m["J"]
                    self.best_metrics = {"refusal_soft": m["refusal_soft"],
                                         "refusal_first": m.get("refusal_first", m["refusal_soft"]),
                                         "kl": m["kl"],
                                         "J": m["J"]}
                    self.best_params = params
                self._save_ckpt()
                self._tick_monitor()
                self._ensure_boundary_cache()
                self.progress.trial(
                    self.attempt, m.get("eval_seconds", 0.0), m["refusal_soft"], m["kl"], m["J"],
                    self.best_J, 0)
        except KeyboardInterrupt:
            self.interrupted = True
            self._save_ckpt()
        finally:
            self.progress.finish()
            self.ev.live_cb = None
        return {"best_params": self.best_params, "best_metrics": self.best_metrics,
                "history": self.history, "attempts": self.attempt,
                "budget_stopped": self.budget_stopped, "interrupted": self.interrupted}


def best_so_far_curve(history: list[dict[str, Any]], key: str = "refusal_soft") -> list[float]:
    """履歴から「その時点までの最良値」の曲線を作る (レポート用)。"""
    out = []
    cur = float("inf")
    for h in history:
        v = h.get(key, float("nan"))
        if v is None:
            v = float("nan")
        if v == v and v < cur:
            cur = v
        out.append(cur if cur != float("inf") else float("nan"))
    return out
