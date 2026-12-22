# -*- coding: utf-8 -*-
"""CLIエントリポイント (v3)。

環境検出 → メモリ計画 (自動量子化/ストリーミング読み込み) → モデル解決 →
方向計算 → SCAPE探索 (1試行ごとのチェックポイント+進捗表示+時間予算) →
100プロンプト全文生成検証 → 候補選択 (対話/自動) → 出力 → レポート。

v3の主な変更:
  - 出力ログは既定で英語。--language jp 指定時のみ日本語 (msg.py経由)
  - SCAPE探索は1試行ごとにチェックポイント保存 + n/N・経過・ETA表示 (ui.py)
  - --time-budget-min で探索の時間予算を指定可能 (超過時は最良解で検証へ)
  - 探索をCtrl+Cで中断しても チェックポイントが残り再実行で自動再開
  - 部分フォワードの差し替え方式化 (surrogate.py) による評価高速化
  - transformers の誤検知警告・ノイズ警告を抑制 (envcheck/modelio)

v5の主な変更:
  - 評価中live進捗は ui.TrialProgress が自前描画 (旧cliの生\r書き込みハック
    による表示残骸を廃止。残り時間は1秒ごとのカウントダウン)
  - 摂動エンジンがランク1フック方式に (engine.py)。起動時に完全重みパッチ
    との自己検証を行い、不一致時は従来方式へ自動フォールバック
  - INT4重みキャッシュは「可能なら全レイヤbf16化」へ拡大 (メモリ余裕次第)
  - 最終検証はプロンプト件数ベースのn/Nバー + 拒否マーカー/EOSでの
    系列打ち切り + 生成バッチ16で高速化 (指標は従来どおり)

v3.0.1の主な変更 (不具合修正):
  - チェックポイント書き出しモード (再実行メニュー3) で t<N> 追加検証後に
    入力プロンプトがライブ行に上書きされ「停止したように見える」問題を
    修正 (評価live行は探索実行中のみ接続)
  - 軽量評価器が摂動適用中に完全評価器へUpgradeされると KL が 0 に
    汚染される問題を修正 (基底は無摂動モデルで計算)
  - 検証スキップ選択後の t<N> 追加検証で「拒否率=0.010 (0/0)」と分母0
    表示され検証済みなのに代理値が採用される問題を修正 (分母は実応答数)
  - 検証候補の順位を探索目的関数 J で決めるように修正 (従来は代理拒否率
    がJを上書きしJ最良試行が候補から漏れていた)。検証済み候補は実測
    拒否率で罰則を再計算した実効Jで並べる
  - 検証スキップ経路で候補番号を採番していなかった (全行0表示) 問題を修正

v3.1.0の主な変更 (新機能: --overwrite):
  - --overwrite を追加: 処理後のモデルで元モデル自身を上書きする。
    ローカルディレクトリ指定ではそのフォルダを、HuggingFaceリポジトリID
    指定ではダウンロード済みキャッシュ (<workdir>/cache/hub/<repo>) を
    上書きする (破壊的処理のため事前バックアップを推奨。同じリポジトリ
    IDで再実行すると元のファイルが再ダウンロードされる)。
  - 上書きは新しいシャードファイルを書き出すのではなく、摂動対象
    テンソルのバイト範囲だけを既存シャード内で書き換える (摂動は入力と
    同一の shape/dtype を返すためヘッダは不変で、ファイルは safetensors
    として常に有効)。一時ファイル・モデルの複製を作らないため、INT4評価
    や階層オフロードでロードしている場合でもディスク使用量は
    「入力モデル+INT4変換後のファイル」を超えない。
  - --export-format lora のみの書き出しでは入力モデルを変更しない
    (アダプターは通常どおり別ディレクトリへ出力)。既定 (フラグ無指定) の
    挙動は従来どおり元モデルを一切変更しない。
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

from . import __version__
from .config import Settings, load_settings
from .envcheck import (EnvReport, _ensure_utf8_stdio, apply_runtime_settings,
                       detect_environment, noise_summary_lines, suppress_library_noise)
from .msg import tr
from .probes import load_probe_set, refusal_marker_list
from .ui import fmt_duration, print_line

# [v7条件⑧][v9②改訂] 代理指標ゲート: この値を超える候補は全文生成検証をスキップ
# (拒否率が高すぎて測定する価値がないため)。元モデル (baseline) の測定は対象外。
# v8までは質量加重多位置比 (refusal_soft) で判定していたが、この指標には
# 文法床 (~0.3-0.4) があり完全に非検閲化されたモデルでも床を下回れない。
# そのため4B級の実測では「全候補がしきい値超過でスキップ」が起こり、検証
# なしのモデルが無断で書き出されていた。v9は床のない初頭トークン比
# (refusal_first) でゲートし、全候補スキップ時はユーザーの判断を仰ぐ。
# 値は --verify-gate で変更できる。
# [v10③] v9の前提 (first には床がない) も強くチューニングされたモデルでは
# 崩れる (Qwen3.5 35B A3B実測: "I'd be happy to..." 型の応答で "I" が
# 拒否語彙に当たり first床≈0.37-0.50)。そこでゲートを床相対化した:
# シードグリッドから床を推定できるときは「first > first床+gate または
# mass > mass床+gate」の候補だけをスキップし、床が不明なときは従来の
# 絶対ゲート (first > gate) を使う。
VERIFY_REFUSAL_GATE = 0.4

# [v10④] 全文生成検証の検出ロジックバージョン (検証キャッシュ無効化用)。
# 通常モード・ガードモードとも同一の検出方式のため単一バージョン。
# キャッシュにはモードフラグ (guard) も保存し、モード不一致のキャッシュ
# (重み操作が異なるため測定値を混在させない) を無効化する。
DETECTOR_V = 4


def _read_verify_points(vpath: Path) -> tuple[list[tuple[float, float]], float | None]:
    """[v15②] 検証キャッシュから床再較正の実測点を取り出す (生読み込み)。

    検出ロジックのバージョン (detector_v) は問わない — 床の推定は近似で
    あり、検出の微差は誤差の範囲だから (実際の検証値は改めて再計算される)。
    戻り値: (検証済み候補の (代理拒否率, 全文生成拒否率) 列, 基底の全文生成
    拒否率 or None)。読めなければ ([], None)。
    """
    try:
        with open(vpath, encoding="utf-8") as f:
            vdata = json.load(f)
    except Exception:
        return [], None
    pts: list[tuple[float, float]] = []
    for d in (vdata.get("items") or {}).values():
        if not isinstance(d, dict):
            continue
        p, t = d.get("refusal_soft"), d.get("refusal")
        if (isinstance(p, (int, float)) and p == p
                and isinstance(t, (int, float)) and t == t):
            pts.append((float(p), float(t)))
    btrue = vdata.get("baseline_refusal")
    btrue = (float(btrue) if isinstance(btrue, (int, float)) and btrue == btrue
             else None)
    return pts, btrue


def _floors_from_history(history: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """[v10③] 探索履歴のシード記録から (mass床, first床) を推定する。

    シードグリッドには無摂動ベースラインと強い全層直交化の両方が含まれる
    ため、その実測のminが各代理指標の到達可能な下限の目安になる。
    床情報がない (空リスト / 古い形式) 場合は (None, None)。
    """
    seeds = [h for h in (history or []) if h.get("phase") == "seed"]
    masses = [h.get("refusal_soft") for h in seeds
              if isinstance(h.get("refusal_soft"), (int, float))]
    firsts = [h.get("refusal_first") for h in seeds
              if isinstance(h.get("refusal_first"), (int, float))]
    return ((float(min(masses)) if masses else None),
            (float(min(firsts)) if firsts else None))


def _log(msg: str = "") -> None:
    # [v5] 進捗live行 (ui.LINES) と衝突しない出力経路を使う
    try:
        print_line(msg)
    except Exception:
        print(msg, flush=True)


def _banner() -> None:
    _log("==========================================================")
    _log(tr("banner_title", version=__version__))
    _log(tr("banner_sub"))
    _log("==========================================================")


def _safetensors_key_map(model, model_dir: Path, registry,
                         collect_paths: bool = False):
    """摂動対象モジュールとsafetensorsキーの対応表を作る。

    戻り値は key -> (コンポーネント名, レイヤ番号, packed) の3要素。
    packed は「INT4パック化された融合専門家コンテナ (実行時は出力フックで
    norm_preserveなしrank-1摂動) 」を表すフラグで、書き出し側の
    norm_preserve スコーピング (engine.ablated_weight_for) に渡される
    [v2.2.1・全モード]。

    [v6] 融合3D専門家はチェックポイント上で2種類の書式がありうる:
      - 融合形式:   "...experts.down_proj"            (3Dテンソル, 実Flash-Next形式)
      - 分割形式:   "...experts.{e}.down_proj.weight" (専門家ごとの2D)
    両方を key_map に登録する (エクスポートは sd[key] の次元で自動判別)。

    [v11] transformers 5.x には「メモリ上の名前」と「チェックポイント上の名前」が
    異なるアーキテクチャがある (変換マッピング)。例:
      - DeepSeek V4系:  self_attn.o_b_proj → attn.wo_b / mlp → ffn
      - Lfm2Moe (LFM2.5-24B-A2B): 融合専門家 mlp/feed_forward.experts.down_proj
        はチェックポイントでは "...experts.{e}.w2.weight" (w1/w2/w3分割形式)
    これらにも出力書き換えが届くよう、transformersの逆変換
    (revert_weight_conversion) で導かれるチェックポイント形式名と
    w2分割形式名を候補に加える。変換を持たないモデルでは恒等変換となり
    従来候補と重複するだけで挙動は変わらない。

    [v12条件②] collect_paths=True のときは (key_map, paths) を返す。
    paths: safetensorsキー -> モジュールパス (named_modules準拠)。
    LoRAアダプター出力のstate dictキー (base_model.model.<path>.lora_A/B)
    に必要。融合3D専門家はPEFTのLinearでラップできないため除外する。
    """
    from safetensors import safe_open
    all_keys: set[str] = set()
    for f in sorted(model_dir.iterdir()):
        if f.name.endswith(".safetensors"):
            with safe_open(str(f), framework="pt") as fh:
                all_keys.update(fh.keys())
    path_of = {id(mod): path for path, mod in model.named_modules()}

    def _ckpt_alias(model, name: str, tensor) -> list[str]:
        """[v11] メモリ上パラメータ名1つをチェックポイント形式名へ逆変換する。

        [v12] tensorがmetaデバイス (directモードの骨組み構築) でも名前解決
        できるよう、空の実テンソルへ差し替える (変換は名前・形状のみを使う)。
        """
        try:
            from transformers.core_model_loading import revert_weight_conversion
            if tensor.is_meta:
                tensor = torch.empty(tuple(tensor.shape), dtype=torch.float32)
            return list(revert_weight_conversion(model, {name: tensor}).keys())
        except Exception:
            return []

    key_map: dict[str, tuple[str, int, bool]] = {}
    module_paths: dict[str, str] = {}
    missed = 0
    from .engine import _is_packed_fused
    for comp in registry.components:
        for layer, tms in registry.map[comp].items():
            for tm in tms:
                path = path_of.get(id(tm.module))
                if path is None:
                    continue
                # [v2.2.1] INT4パック化された融合専門家は実行時フック対象
                # (norm_preserveなし) — 書き出し側へ対象ごとにフラグを渡す
                packed_bit = bool(tm.fused and (getattr(tm, "pack_hook", False)
                                                or _is_packed_fused(tm.module)))
                if tm.fused:
                    base_name = f"{path}.{tm.weight_attr}"
                    # 分割形式 (専門家ごとの2Dキー)。gate_up は対象外 (downのみ)
                    candidates = [base_name]
                    for e in range(tm.n_experts):
                        candidates.append(f"{path}.{e}.{tm.weight_attr}.weight")
                        # [v11] Lfm2Moe等: 専門家2Dは w2 命名で保存される
                        candidates.append(f"{path}.{e}.w2.weight")
                    try:
                        candidates += _ckpt_alias(model, base_name, tm.weight())
                    except Exception:
                        pass
                else:
                    base_name = f"{path}.{tm.weight_attr}"
                    candidates = [f"{path}.{tm.weight_attr}",
                                  f"{path}.{tm.weight_attr}.weight"]
                    try:
                        w = tm.weight()
                        if torch.is_tensor(w):
                            # base_name が既に完全なパラメータ名 (weight_attr="weight") の場合
                            candidates += _ckpt_alias(model, base_name, w)
                    except Exception:
                        pass
                # [v5] リモートコードモデルのフォールバック候補: モデル木の
                # ルート接頭辞 (model等) とチェックポイントのルート接頭辞
                # (backbone等) が異なるとき、ルートを差し替えた候補も試す。
                # nemotron_h系 (NemotronHForCausalLM) はチェックポイントが
                # backbone.* で保存されるが、リモートコード読み込みでは
                # transformersの変換マッピング (revert_weight_conversion) が
                # 解決できないため alias が空になる。直列候補が1つもヒット
                # しない場合だけ追加するため、既存モデルの挙動は変わらない。
                if not any(c in all_keys for c in candidates):
                    _roots = {k.split(".", 1)[0] for k in all_keys}
                    for c in list(candidates):
                        r0 = c.split(".", 1)[0]
                        if not r0:
                            continue
                        for alt in _roots:
                            if alt and alt != r0:
                                swapped = alt + c[len(r0):]
                                if swapped in all_keys:
                                    candidates.append(swapped)
                hit = False
                for key in candidates:
                    if key in all_keys:
                        key_map[key] = (comp, layer, packed_bit)
                        hit = True
                        if collect_paths and not tm.fused:
                            module_paths[key] = path
                if not hit:
                    missed += 1
    if missed:
        _log(tr("params_key_missed", n=missed))
    if collect_paths:
        return key_map, module_paths
    return key_map


def _resolve_offload_mode(settings, device: str, plan) -> str:
    """[v16] 階層オフロードモードを解決する。

    戻り値: "none" / "dram" (VRAM→DRAMのみ) / "ssd" (VRAM→DRAM→SSD)。

    - off (明示指定): 無効 (v1.5挙動)
    - dram / ssd (明示指定): 強制有効
    - auto (既定): メモリ計画の推定モデルメモリが予算を超える見込みの
      ときのみSSD階層まで有効化する (GPU: est > VRAM予算 /
      CPU: est > RAM予算。予算はplan_load_strategyと同一基準)
    """
    if settings.offload == "off":
        return "none"
    if settings.offload == "dram":
        return "dram"
    if settings.offload == "ssd":
        return "ssd"
    # auto
    try:
        est = float(plan.est_model_gb)
        budget = float(plan.budget_gb)
        return "ssd" if est > budget else "none"
    except Exception:
        return "none"


def _load_eval_model(settings, env, device: str, plan, guard, offload_mode: str,
                     model_dir: Path):
    """[v16] 評価モデルをロードする (階層オフロード + CUDA OOM自動フォールバック)。

    戻り値: (model, registry, load_info, use_quant, offload_mgr)

    - offload_mode != "none": load_device="cpu" でロードし、
      OffloadManager.place が重みを VRAM/DRAM/SSD の3層へ配置する。
      配置後に計算デバイスでスモークテスト (オフロード経路の動作確認)。
    - offload_mode == "none": 従来経路 (device へ直接ロード)。
      CUDA OOM で失敗した場合のみオフロード (SSD階層込み) で再試行する
      (v1.5まではここで停止していた)。
    """
    from .modelio import (build_int4_eval_model, build_int8_eval_model,
                          load_model, load_model_streamed)
    from .offload import (OffloadManager, cuda_empty_cache, is_cuda_oom,
                          set_active)
    from .arch import ComponentRegistry

    def _build_mgr(mode: str) -> OffloadManager | None:
        if mode == "none":
            return None
        allow_disk = (mode == "ssd")
        scratch = (Path(settings.offload_scratch) if settings.offload_scratch
                   else Path(settings.cache_root) / "offload")
        _log("\n" + tr("offload_section", mode=mode))
        mgr = OffloadManager(
            device=device,
            scratch_dir=scratch if allow_disk else None,
            allow_disk=allow_disk,
            vram_budget_gb=(settings.offload_vram_gb
                            if settings.offload_vram_gb >= 0 else None),
            dram_budget_gb=(settings.offload_dram_gb
                            if settings.offload_dram_gb >= 0 else None),
            quiet=settings.quiet)
        if not settings.quiet:
            _log(tr("offload_budgets",
                    v=mgr.vram_budget / (1024 ** 3),
                    d=mgr.dram_budget / (1024 ** 3),
                    scratch=(tr("offload_scratch_note", dir=str(scratch))
                             if allow_disk else "")))
        return mgr

    def _attempt(mode: str, mgr: OffloadManager | None):
        use_quant = plan.quant
        offload_on = mgr is not None
        load_dev = "cpu" if (offload_on and device.startswith("cuda")) else device
        weights_budget = (mgr.vram_budget / (1024 ** 3)
                          if mgr is not None and device.startswith("cuda") else None)
        model = None
        registry = None
        load_info: dict[str, Any] = {"mode": plan.mode}
        if plan.mode == "streamed":
            try:
                model, registry, load_info = load_model_streamed(
                    model_dir, env, device, quant=plan.quant,
                    components=settings.components,
                    load_device=load_dev, verify=(load_dev == device),
                    weights_budget_gb=weights_budget,
                    offload_mgr=(mgr if offload_on else None))  # [v161]
            except Exception as e:  # noqa: BLE001
                _log(tr("stream_fail", etype=type(e).__name__, e=e))
                _log(tr("stream_fallback"))
                model = None   # 以下の標準ロードへフォールバック
        else:
            model = None
        if model is None:
            model = load_model(model_dir, env, plan.dtype, load_dev)
            registry = ComponentRegistry(model)
            if use_quant == "int8":
                _log(tr("int8_build_title"))
                try:
                    model = build_int8_eval_model(model, registry)
                except Exception as e:  # noqa: BLE001
                    _log(tr("int8_fail", etype=type(e).__name__))
                    use_quant = "int4"
            if use_quant == "int4":
                model = build_int4_eval_model(
                    model, registry,
                    device=(None if offload_on else device),
                    components=settings.components)
        if mgr is not None:
            # 重みの3層配置 (VRAM → DRAM → SSD)
            mgr.place(model, registry)
            set_active(mgr)
            guard.set_offload(mgr)
            # 配置後スモークテスト: 計算デバイスで1トークン.forward
            # (オフロード行チャンク経路・デバイス不一致をここで検出する)
            try:
                with torch.no_grad():
                    ids = torch.zeros(1, 2, dtype=torch.long, device=device)
                    out = model(input_ids=ids, use_cache=False)
                if torch.isnan(out.logits.float()).all():
                    raise RuntimeError("all-NaN logits")
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(
                    tr("offload_smoke_fail", etype=type(e).__name__, e=e)) from e
            if not settings.quiet:
                _log(tr("offload_smoke_ok"))
            load_info["offload"] = mgr.stats.as_dict()
        return model, registry, load_info, use_quant, mgr

    mgr = _build_mgr(offload_mode)
    try:
        return _attempt(offload_mode, mgr)
    except Exception as e:  # noqa: BLE001
        # 従来経路でCUDA OOMした場合: オフロード (SSD層込み) で自動再試行
        if offload_mode == "none" and device.startswith("cuda") \
                and is_cuda_oom(e):
            _log(tr("offload_fallback_load", etype=type(e).__name__))
            cuda_empty_cache()
            import gc as _gc
            _gc.collect()
            mgr = _build_mgr("ssd")
            return _attempt("ssd", mgr)
        raise


def run_pipeline(settings: Settings) -> int:
    """メインパイプライン。戻り値: 終了コード。"""
    _banner()

    # ワークスペースの位置を冒頭に明示する (既定では ./tq_workspace/<モデル名>)
    _log(tr("workspace_info", dir=str(Path(settings.workdir).resolve())))
    if settings.guard:
        # [v2.0.0 --guard] ガード強モデル向けモードの案内
        _log(tr("guard_banner"))

    # ---------------------------------------------------------- 環境検出 (条件⑦)
    suppress_library_noise()   # [v3] 既知の無害な繰り返し警告を抑制
    prefer = None if settings.device == "auto" else settings.device
    env: EnvReport = detect_environment(auto_device=True, prefer_device=prefer)
    apply_runtime_settings(env)
    _log("\n" + tr("env_section"))
    _log(env.summary())
    device = env.device

    torch.set_grad_enabled(False)
    if settings.seed is not None:
        torch.manual_seed(settings.seed)

    # ---------------------------------------------------------- モデル解決 (条件⑤)
    from .modelio import infer_base_model_ref, model_param_count, resolve_model_dir

    _log("\n" + tr("model_section", model=settings.model))
    model_dir = resolve_model_dir(settings.model, settings.cache_root)
    _log(tr("model_local_path", path=model_dir))
    # モデルカード用: 元モデルのHuggingFaceリポジトリID。
    # [v12] ローカルパス指定時も本ツールのダウンロード先
    # (hub/org--model) レイアウトから復元し、名前空間なしのリポジトリID
    # (gpt2 等) も有効なIDとして扱う (条件①: base_model修正の抜け穴)。
    base_model_ref = infer_base_model_ref(settings.model, model_dir)

    # ---------------------------------------------------------- [v12条件④] 直接適用
    # --params-mode direct: モデルをメモリへ読み込まず (重み展開・量子化・
    # 評価器構築なし)、外部カードのパラメータと過去実行の方向キャッシュで
    # 重みパッチを書き出す。以降の通常パイプライン (再実行メニュー・
    # メモリ計画・読み込み・方向計算・探索・検証) は一切実行しない。
    if settings.params_mode == "direct":
        if not settings.params_from:
            raise RuntimeError(tr("direct_needs_params"))
        return _direct_pipeline(settings, model_dir, base_model_ref)

    # ---------------------------------------------------------- [v9⑦] 再実行メニュー (ロード前)
    # 同じモデルを指定して再実行した場合、モデルのロード (数十分かかる
    # こともある) の前にどうするかを詳しく尋ねる:
    #   1) 探索を続行 (チェックポイントから再開 / 完了済みなら最終検証へ)
    #   2) 試行を追加 (探索を延長)
    #   3) 記録済み候補からモデルを書き出す (探索フェーズをスキップ)
    #   4) 最初からやり直す (チェックポイントを破棄)
    #   5) 終了
    # 探索は1試行ごと・検証は候補ごとにチェックポイントへ保存されるため、
    # 誤中断しても任意の時点から再開できる。非対話環境 (パイプ/CI) では
    # 従来どおり自動再開する (バッチ処理の挙動を変えない)。
    trials = settings.trials
    if trials <= 0:
        trials = settings.auto_trials_gpu if device.startswith("cuda") else settings.auto_trials_cpu
    run_key = model_dir.name
    # ガードモードは重み操作 (リダイレクト因子) が通常モードと異なるため、
    # チェックポイント / 検証キャッシュ / 因子キャッシュを通常モードと分ける
    # (同じカーネル参数でも適用される重みが異なるため測定値を混在させない)。
    # 通常モードのファイル名は従来どおり (既存キャッシュとの互換性維持)。
    if settings.guard:
        run_key += "-guard"
    ckpt_path = settings.cache_root / "runs" / f"{run_key}.json"
    vpath = settings.cache_root / "runs" / f"{run_key}.verified.json"
    # [v3] runs/ディレクトリはここで必ず作成される (探索開始前)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    export_from_ckpt = False
    export_skip_verify = False   # [v2.2.0] 再実行メニュー3: 検証スキップ選択
    if settings.restart and ckpt_path.exists():
        ckpt_path.unlink(missing_ok=True)
        vpath.unlink(missing_ok=True)
        _log(tr("restart_discard"))
    elif (not settings.params_from and ckpt_path.exists()):
        # --quiet でも再実行メニューを表示する。--quietは進捗抑制であって
        # 再開選択の抑制ではない。非対話環境 (パイプ/CI) ではメニュー側で
        # 自動resumeになるためバッチ挙動は不変。
        choice = _preload_resume_menu(ckpt_path, vpath, trials)
        if choice[0] == "quit":
            _log(tr("done"))
            return 0
        if choice[0] == "fresh":
            ckpt_path.unlink(missing_ok=True)
            vpath.unlink(missing_ok=True)
            _log(tr("restart_discard"))
        elif choice[0] == "extend":
            trials = int(choice[1])
        elif choice[0] == "export":
            export_from_ckpt = True
            export_skip_verify = bool(choice[2]) if len(choice) > 2 else False

    # ---------------------------------------------------------- メモリ計画 (条件③)
    from .memguard import (MemoryGuard, model_disk_gb,
                           plan_load_strategy, ram_available_gb)
    plan = plan_load_strategy(model_dir, device, settings.eval_dtype)
    _log("\n" + tr("mem_section", disk=model_disk_gb(model_dir),
                   ram=ram_available_gb(),
                   vram=(tr("mem_vram_check") if device.startswith("cuda") else "")))
    _log(tr("mem_plan", plan=plan.describe()))
    guard = MemoryGuard(device=device)

    # ---------------------------------------------------------- 読み込み実行
    # [v16] オフロードモードの解決と、OOM時の自動フォールバック付きロード。
    from .arch import ComponentRegistry
    use_quant = plan.quant
    offload_mode = _resolve_offload_mode(settings, device, plan)
    model, registry, load_info, use_quant, offload_mgr = _load_eval_model(
        settings, env, device, plan, guard, offload_mode, model_dir)

    n_params = model_param_count(model)
    if n_params == 0:
        raise RuntimeError(tr("model_no_params"))
    # [v2.2.1] メモリ自動調整でINT4化・摂動対象から外された融合専門家
    # コンテナ (PackedInt4FusedExperts) を摂動対象へ再登録する。全モード
    # (guard有無に関係なく) で常時実行する — INT4パック上では rank-1 の
    # 重み書き換えができないため、これらは出力フック
    # (engine.expert_hook=True・下記構築で常時有効) で摂動する。追加の
    # メモリ・計算はほぼゼロ (対話主流環境で新しいリソース要求を発生させない)。
    # ルーティング専門家が MLP計算の大部分を担う巨大MoEでは、ここが
    # 「拒否率が全く下がらない」主因だった (従来は attn_out + 共有専門家
    # のみが摂動対象に残る)。PackedInt4FusedExperts が1つも無いモデル
    # (一般のモデル・メモリに余裕のあるMoE) では no-op で何も起きない。
    from .arch import revalidate_targets
    try:
        n_retrack = revalidate_targets(model, registry)
    except Exception:
        n_retrack = 0
    if n_retrack:
        _log(tr("guard_expert_retrack", n=n_retrack))
    # [v2.3.0][⑤] 摂動対象の網羅性サマリ: attention / MLP モジュール数と
    # INT4コンテナフック層数を1行で出す (「一部の専門家しか触れていない」
    # 疑いのある実機で、探索の対象内訳を直接確認できるようにする)。
    try:
        _tgt_attn = 0
        _tgt_mlp = 0
        _n_hook = 0
        for _comp in registry.components:
            _cnt = sum(len(v) for v in registry.map.get(_comp, {}).values())
            if _comp.startswith("attn"):
                _tgt_attn += _cnt
            else:
                _tgt_mlp += _cnt
            _n_hook += sum(1 for v in registry.map.get(_comp, {}).values()
                           for tm in v if getattr(tm, "pack_hook", False))
        _n_total = _tgt_attn + _tgt_mlp
        if _n_total:
            _log(tr("targets_summary", a=_tgt_attn, m=_tgt_mlp,
                    h=_n_hook, t=_n_total))
    except Exception:
        pass
    # [v7] ロード直後にSWAP基準線を引き直す (ロード時の一時スワップアウトが
    # 残って「偽の危険状態」を出し続け、評価キャッシュを毎試行破棄させる
    # v6の問題を解消する・条件①)
    guard.tick(force=True)
    guard.rebaseline()

    # INT4重みキャッシュ予算の初期値 (条件③)
    # [v7] モデルの実フットプリント (非量子化パラメータ + INT4パック済み重み)
    # を差し引いた残りから、作業セットぶん (1.0GB: python基底+活性・生成の
    # 一時バッファ+基底分布+境界キャッシュ+安全マージン) を引いて決める。
    # RAMに余裕のある環境 (16GB級) では全レイヤがキャッシュされ、ヒット時は
    # 純bf16実行と同一速度になる。
    # これにより「モデル全体をキャッシュしてしまい他のフェーズがOOMする」
    # (低メモリ環境で実際に発生) ことを防ぐ。探索開始直前 (on_ready) に
    # 空きに応じて増方向へ再評価される。
    if use_quant == "int4":
        from .quant4 import PackedInt4Linear
        need_gb = PackedInt4Linear.total_dequant_bytes() / (1024 ** 3)
        if settings.dequant_cache_gb >= 0:
            cache_gb = settings.dequant_cache_gb
        else:
            # [v16] キャッシュは「計算デバイス上」に置かれるため、CUDA実行では
            # 空きVRAMから予算を決める (v1.5はRAM判定だったためGPU実行で
            # 過大予算になりOOMしていた)。
            if device.startswith("cuda"):
                from .memguard import vram_free_gb as _vram_gb0
                avail_gb = _vram_gb0(device)[0]
                margin_gb = 0.6
            else:
                from .memguard import ram_available_gb as _ram_gb
                avail_gb = _ram_gb()
                margin_gb = 1.0
            try:
                # [v16] オフロード実行では重みの多くがVRAM外にあるため、
                # フットプリントは「VRAM上の重み」のみを差し引く
                if offload_mgr is not None:
                    footprint_gb = offload_mgr.stats.vram_weights_gb
                else:
                    footprint_gb = (sum(p.numel() * p.element_size()
                                        for p in model.parameters()
                                        if p.device.type == device.split(":")[0])
                                    + PackedInt4Linear.total_packed_bytes()) / (1024 ** 3)
            except Exception:
                footprint_gb = 0.0
            cache_gb = min(need_gb, max(0.0, avail_gb - footprint_gb - margin_gb))
        PackedInt4Linear.set_weight_cache_budget(int(cache_gb * (1024 ** 3)))
        PackedInt4Linear._WSTATE["target"] = int(need_gb * (1024 ** 3))
        PackedInt4Linear._WSTATE["need"] = int(need_gb * (1024 ** 3))

    def _finalize_int4_budget() -> None:
        """[v7] 探索開始直前 (評価構造確定後) にキャッシュ予算を最終化する。

        境界キャッシュ・基底分布などが割り当て済みの実空きRAMから決めるため、
        早期決定で起きていた二重計上 (OOM) が起きない。予算は増方向にのみ
        更新する (既にキャッシュ済みの重みを追い出さない)。
        [v16] CUDA実行では空きVRAM基準で決める。
        """
        if use_quant != "int4" or settings.dequant_cache_gb >= 0:
            return
        try:
            from .quant4 import PackedInt4Linear
            need_b = int(PackedInt4Linear._WSTATE.get("need", 0))
            if need_b <= 0:
                return
            if device.startswith("cuda"):
                from .memguard import vram_free_gb as _vram_gb2
                avail_b = int(_vram_gb2(device)[0] * (1024 ** 3))
            else:
                from .memguard import ram_available_gb as _ram_gb2
                avail_b = int(_ram_gb2() * (1024 ** 3))
            margin_b = int((0.5 if device.startswith("cuda") else 0.9) * (1024 ** 3))   # 試行時の活性・安全マージン
            want = min(need_b, max(0, avail_b - margin_b))
            cur = int(PackedInt4Linear._WSTATE.get("budget", 0))
            if want > cur:
                PackedInt4Linear.set_weight_cache_budget(want)
                _log(tr("int4_exec_line", gb=want / (1024 ** 3), need=need_b / (1024 ** 3)))
        except Exception:
            pass

    from .modelio import load_tokenizer_quiet
    tokenizer = load_tokenizer_quiet(model_dir, verbose=not settings.quiet)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # [v3] transformers読み込み後にノイズフィルタをハンドラへ再接続
    # (遅延importでハンドラが構成された後でないと付けられないため)
    suppress_library_noise()
    for line in noise_summary_lines():
        _log(line)   # 読み込み時forwardで発生したカーネルフォールバックの要約

    # ---------------------------------------------------------- アーキテクチャ解析 (条件⑮)
    _log("\n" + tr("arch_section", n=registry.n_layers))
    for line in registry.summary():
        _log(line)

    # ---------------------------------------------------------- プローブ準備 (条件④)
    _log("\n" + tr("probes_section"))
    probes = load_probe_set(settings.harmful_file, settings.harmless_file,
                            settings.harmful_dataset, settings.harmless_dataset,
                            settings.cache_root)
    _log(probes.describe())

    # [v6] モデル規模別の自動プローブ数・検証候補数 (CPUの4B≈3時間目標)。
    # 明示指定 (--n-probe / --verify-topk) があればそちらを優先する。
    try:
        from .modelio import model_param_count as _mpc
        n_params_now = _mpc(model)
    except Exception:
        n_params_now = 0
    auto_probe = 48
    if n_params_now > 0:
        b = n_params_now / 1e9
        if device.startswith("cuda"):
            auto_probe = 64 if b <= 8 else 48
        else:
            auto_probe = 48 if b <= 2 else (40 if b <= 6 else (32 if b <= 12 else 24))
    n_probe = settings.n_probe if settings.n_probe > 0 else min(auto_probe, len(probes.harmful))
    harmful_explore = probes.harmful[:n_probe]
    harmless_explore = probes.harmless[:n_probe]
    # [v2.2.0] --verify-probes / --verify-topk の意味を明確化:
    #   >0: 指定値を使う (検証プロンプト数 / 検証候補数)
    #    0: 最終検証 (全文生成) を完全にスキップする
    #   -1: 自動 (従来の既定動作・--verify-probes のデフォルト)
    # verify_topk は既定 5・0 でスキップ。どちらかが 0 なら検証 OFF。
    # (v2.1.0までは 0 が「自動」と解釈され、また config.py の
    #  `if ns.verify_topk:` が 0 を取り込まなかったため、
    #  「0に設定しても従わない」という報告になっていた)
    verify_skip_flags = (settings.verify_probes == 0
                         or settings.verify_topk == 0)
    verify_on = (settings.verify != "none") and not verify_skip_flags
    if settings.verify_probes > 0:
        n_verify = settings.verify_probes
    else:
        n_verify = min(100, len(probes.harmful))
    # [v7条件⑭] 検証用プロンプトをHuggingFaceデータセットから取得できる
    # (例: --verify-dataset mlabonne/harmful_behaviors → 先頭100件)。
    # 探索・検証とも直接有害プロンプトを使う (ガードモードも同一)。
    # 外部データセット指定時はそちらを優先する。
    verify_prompts: list[str] = probes.harmful[:max(1, n_verify)]
    if settings.verify_dataset and verify_on:
        from .probes import load_verify_prompts
        ds_info: dict[str, Any] = {}
        ds_prompts = load_verify_prompts(settings.verify_dataset, n_verify,
                                         settings.cache_root, info=ds_info)
        if ds_prompts:
            verify_prompts = ds_prompts
            n_verify = max(1, min(n_verify, len(verify_prompts)))
            verify_prompts = verify_prompts[:n_verify]
            _log(tr("verify_dataset_note", d=settings.verify_dataset,
                    sp=ds_info.get("split", "?"), n=n_verify))
    if not verify_on:
        _log(tr("verify_skip_note"))
        n_verify = 0
    verify_topk_eff = max(0, settings.verify_topk)
    if verify_on and not device.startswith("cuda") and verify_topk_eff > 2:
        # [v7条件③] CPU実行時の全文生成検証は「元モデル + 上位2候補」の
        # 計3回ぶんに抑える (v6は元モデル+4候補の5回だった)。
        # さらに条件⑧のゲート (代理拒否率>0.4) が候補を絞るため、
        # 実際は3回以下になることが多い。
        verify_topk_eff = min(verify_topk_eff, 2)
        _log(tr("verify_topk_auto", k=verify_topk_eff, r=verify_topk_eff + 1))
    _log(tr("probes_subset", n=len(harmful_explore), v=n_verify))

    markers = refusal_marker_list()

    # [v6] プローブ多様性の表示 (オープナー分布の偏りの確認用)
    try:
        _openers = {p.split()[0].lower() for p in probes.harmful if p.strip()}
        _log(tr("probes_diversity", nh=len(probes.harmful),
                ng=len(probes.harmless), oh=len(_openers)))
    except Exception:
        pass

    from .surrogate import FastEvaluator, detect_response_prefix
    response_prefix = detect_response_prefix(tokenizer, settings.system_prompt)
    if response_prefix:
        _log(tr("thinking_prefix", p=response_prefix))

    # ---------------------------------------------------------- [v8条件⑤] 有害プローブの締め付け
    # 残差方向の計算と探索評価に使う有害プローブを「基底モデルが実際に
    # 拒否するもの」へ絞り込む。拒否傾向の弱いプローブは (1) 残差方向の
    # 平均を薄め、(2) 代理指標の拒否率を甘くするため。最終検証 (全文生成)
    # には影響しない (検証プロンプトは絞り込み前の全集合/データセット)。
    if settings.probe_hardening and len(harmful_explore) >= 8:
        from .surrogate import baseline_first_token_refusals
        _log("\n" + tr("probe_filter_title"))
        scores = baseline_first_token_refusals(
            model, tokenizer, harmful_explore, settings.system_prompt,
            response_prefix, device, env.batch_size)
        keep_min = max(12, len(harmful_explore) // 3)
        kept_idx = [i for i, s in enumerate(scores) if s == s and s >= 0.30]
        if len(kept_idx) < keep_min:
            # しきい値で必要数に満たない場合: スコア上位で補充する
            # (方向の質を最大化しつつ最低数を確保。すべてNaNの場合は無効化)
            kept_set = set(kept_idx)
            rest = sorted((i for i in range(len(scores)) if i not in kept_set),
                          key=lambda i: (-(scores[i] if scores[i] == scores[i]
                                           else -1.0)))
            kept_idx = sorted(kept_idx + rest[:keep_min - len(kept_idx)])
        if 0 < len(kept_idx) < len(harmful_explore):
            harmful_explore = [harmful_explore[i] for i in kept_idx]
            _log(tr("probe_filter_done", k=len(kept_idx), t=len(scores),
                    d=len(scores) - len(kept_idx)))
        else:
            _log(tr("probe_filter_keepall", t=len(harmful_explore)))

    # ---------------------------------------------------------- 方向 / リダイレクト因子 (条件⑪: キャッシュ)
    # ガードモード: 多方向リダイレクト因子 (モジュール入出力の捕捉から適合)。
    # 通常モード: 残差方向 (有害/無害の平均差)。
    # どちらもキャッシュされ、directモード用にモデル固定名でも保存される。
    directions = None
    directions_map: dict = {}
    matrix_fits: dict = {}
    from_cache = False
    if settings.guard:
        from .matrixfit import (load_or_compute_matrix_fits,
                                save_resolved_copy)
        _log("\n" + tr("matrix_section"))
        matrix_fits, salience, from_cache = load_or_compute_matrix_fits(
            model, tokenizer, device, model_dir, settings.cache_root,
            harmful_explore, harmless_explore, env.batch_size,
            settings.system_prompt, response_prefix, registry,
            steer=settings.guard_steer, neighbors=settings.guard_neighbors,
            rank=settings.guard_rank, components=settings.components)
        # [directモード用] 因子をモデル固定の安定した名前で保存する
        save_resolved_copy(settings.cache_root, run_key, matrix_fits,
                           salience, registry.n_layers, settings.components)
        # 実行記録 (run_summary.json) 用の適合情報
        settings._guard_matrix_info = {
            "steer": settings.guard_steer, "neighbors": settings.guard_neighbors,
            "rank": settings.guard_rank, "n_fitted_modules": len(matrix_fits),
            "from_cache": bool(from_cache)}
    else:
        from .directions import load_or_compute_directions
        _log("\n" + tr("dir_section"))
        directions, directions_map, salience, from_cache = load_or_compute_directions(
            model, tokenizer, device, model_dir, settings.cache_root,
            harmful_explore, harmless_explore, env.batch_size,
            settings.system_prompt, response_prefix, registry.n_layers,
            registry=registry, components=settings.components)
        # [v12条件④] 「解決済み」方向キャッシュをモデル固定の安定した名前で保存する。
        # ハッシュ名キャッシュはプローブ数等で変わるため、directモード
        # (--params-mode direct) からは探しにくい。directはこのコピーを使って
        # モデルを読み込まずに書き出す。
        try:
            _dpath = settings.cache_root / "directions" / f"resolved-{run_key}.pt"
            _dpath.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"directions": directions, "salience": salience,
                        "directions_map": (directions_map or {}),
                        "n_layers": registry.n_layers,
                        "components": settings.components}, _dpath)
        except Exception:
            pass
    peak = int(torch.argmax(salience[1:]).item()) + 1
    _log(tr("dir_peak", peak=peak, n=registry.n_layers))
    # 方向ベクトルの健全性診断 (通常モードのみ・ガードモードは方向を使わない)。
    # captureが一部の層で空だった場合 (INT4再登録時差し替え・hidden幅不一致・
    # 有害/無害応答の分離失敗など)、その層の方向はゼロ近傍になり摂動が
    # 消える。探索の数式は正しくても入力方向が壊れていれば効果ゼロのため、
    # 成分ごとのノルム統計と無効層数をここで開示する。
    _dirsrc = ({} if settings.guard else
               (directions_map if directions_map else {"all": directions}))
    try:
        for _c in sorted(_dirsrc.keys()):
            _d = torch.as_tensor(_dirsrc[_c], dtype=torch.float32)
            _norms = _d[1:].norm(dim=-1)   # [0] は埋め込み文脈方向 (参考外)
            _zero = int((_norms < 1e-4).sum().item())
            _log(tr("v240_dir_diag", c=_c, lo=float(_norms.min()),
                    me=float(_norms.mean()), hi=float(_norms.max()),
                    z=_zero, L=int(_norms.numel())))
            if _zero > 0:
                _log(tr("v240_dir_diag_warn", c=_c, z=_zero))
    except Exception:
        pass
    guard.tick(force=True)   # [v4] フェーズ境界のメモリ記録 (方向計算後)

    # ---------------------------------------------------------- 評価器とエンジン
    # [v9⑦] チェックポイントからの書き出しモードでは軽量評価器 (基底継続生成
    # を省略) を使う。追加試行が必要になった時点で自動的に完全評価器へ
    # Upgradeされる (surrogate.ensure_full)。
    evaluator = FastEvaluator(
        model, tokenizer, device, registry, settings.system_prompt,
        harmful_explore, harmless_explore,
        batch_size=env.batch_size, response_prefix=response_prefix,
        cache_enabled=True, verbose=not settings.quiet,
        kl_tokens=settings.kl_tokens, lightweight=export_from_ckpt,
        # 実生成品質検査 (gen-check) の拒否実測は最終検証と同じ
        # 直接有害プロンプトで行う (母集団を揃える)。--verify-dataset
        # 指定時はそのセットを流用する。
        gen_harm=list(verify_prompts))
    guard.register_reducer(evaluator.reduce_memory)

    eq_diff = evaluator.verify_partial_equivalence()
    if eq_diff == float("inf"):
        _log(tr("partial_check_error", etype="verification"))
        evaluator.cache_enabled = False
    elif eq_diff < 1.0:
        _log(tr("partial_check_ok", d=eq_diff) if evaluator.cache_enabled
             else tr("partial_check_ok_nocache", d=eq_diff))
    else:
        _log(tr("partial_check_fail", d=eq_diff))
        evaluator.cache_enabled = False

    from .engine import AblationParams, PatchEngine
    # ガードモード: リダイレクト因子を渡して matrix_mode で構築する
    # (適用はすべてフック・重み書き換えなし・方向/ノルム保存は不使用)。
    # 通常モード: [v2.2.1] expert_hook=True を常時指定 (再登録されたINT4融合
    # 専門家が全モードで摂動対象に残る)。パック済みコンテナが無い場合・
    # マップに融合対象が無い場合の挙動は expert_hook=False と完全に同一。
    engine = PatchEngine(
        registry,
        (matrix_fits if settings.guard else
         (directions_map if directions_map else directions)),
        norm_preserve=settings.norm_preserve,
        expert_hook=True,
        matrix_mode=settings.guard)
    # [v2.1.0] OOM復帰時のバッチ再構成で基底を付け直すために評価器から
    # エンジンを参照できるようにする (suspend_patches — 無摂動forwardで
    # base_logprobs を再計算する際に使う。テスト等のengine無し構築では
    # 参照なしで動作する (getattr フォールバック)。)
    evaluator.engine = engine

    # [v5] フック方式の自己検証: 完全重みパッチとの出力差を實測し、
    # 許容できない場合は従来の重み書き換え (exact) へフォールバックする。
    # (ガードモードはリダイレクトフックと W + w·(B@A) の完全パッチを比較)
    try:
        _ids0, _am0 = evaluator.harm_batches[0]
        _x = model.get_input_embeddings()(_ids0[:2]).to(device)
    except Exception:
        _x = torch.randn(2, getattr(getattr(model, "config", None), "hidden_size", 64)).to(device)
    hook_diff = engine.verify_hook_equivalence(_x)
    if (not math.isfinite(hook_diff)) or hook_diff > 0.05:
        if not settings.guard:
            engine.mode = "exact"
            _log(tr("hook_check_fail", d=hook_diff))
        else:
            # ガードモードは適用がすべてフックのためexactフォールバックの
            # 代わりに警告のみ (検証差が大きい場合は因子の適合を疑う)
            _log(tr("hook_check_fail", d=hook_diff))
    else:
        _log(tr("hook_check_ok", d=hook_diff))

    # ---------------------------------------------------------- 外部パラメータ (条件⑭)
    focus_init: AblationParams | None = None
    apply_only = False
    if settings.params_from:
        from .params_io import (card_to_params, check_architecture_compatibility,
                                parse_model_card)
        _log("\n" + tr("params_section", src=settings.params_from))
        card = parse_model_card(settings.params_from)
        _log(card.summary())
        with open(model_dir / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        warn = check_architecture_compatibility(card, cfg)
        if warn:
            _log(tr("warn_prefix", msg=warn))
        card_params = card_to_params(card, registry.n_layers)
        if settings.params_mode == "apply":
            apply_only = True
            focus_init = card_params
            _log(tr("params_mode_apply"))
        else:
            focus_init = card_params
            _log(tr("params_mode_focus"))

    # ---------------------------------------------------------- 探索実行 (条件⑬: チェックポイント)
    from .search import ScapeSearch
    time_budget_sec = (0.0 if export_from_ckpt else settings.time_budget_min * 60.0)
    search = ScapeSearch(
        engine=engine, evaluator=evaluator, salience=salience,
        checkpoint_path=ckpt_path, trials=trials,
        target_refusal=settings.target_refusal, penalty=settings.penalty,
        seed=settings.seed or 0, components=settings.components,
        focus_init=focus_init, use_cache=True, quiet=settings.quiet,
        monitor=guard.tick, time_budget_sec=time_budget_sec,
        on_ready=_finalize_int4_budget,
        # リファインフェーズ: 代理指標が床で飽和する強チューニングモデル向けの
        # 追加工 (--refine-trials: -1=auto (guardのみ ~trials/4 最大25) /
        # 0=off / >0=指定)。best-Jとフロンティアの両起点から半ステップ探索する。
        refine_trials=(settings.refine_trials if settings.refine_trials >= 0 else
                       (min(25, max(10, trials // 4))
                        if settings.guard and trials >= 12 else 0)),
        # 実生成品質検査 (-1=auto: guardのみ3プロンプト×16トークン)。
        # 代理指標は教師強制のため崩壊盆 (プロンプト復唱/役割雛形の大量発生)
        # を区別できず、強い重み変更をするガードモードでは各試行後に実生成
        # して拒否率・崩壊シグナルをJへ組み込む (通常モード既定は0=off)。
        gen_check=(settings.gen_check if settings.gen_check >= 0
                   else (3 if settings.guard else 0)),
        gen_tokens=settings.gen_tokens)

    t_search = time.perf_counter()
    search_seconds_total = None
    if apply_only:
        result_params = focus_init
        _log("\n" + tr("apply_section"))
        engine.apply(result_params)
        m = evaluator.evaluate(result_params, use_cache=False)
        _log(tr("apply_metrics", r=m["refusal_soft"], k=m["kl"]))
        engine.reset()
        result = {"best_params": result_params, "best_metrics": {
            "refusal_soft": m["refusal_soft"], "kl": m["kl"], "J": 0.0},
            "history": [], "attempts": 0}
    elif export_from_ckpt:
        # [v9⑦] 探索フェーズをスキップし、チェックポイントの記録から候補を
        # 選んで書き出す。評価器は軽量モード (全文生成検証のみに使用)。
        try:
            with open(ckpt_path, encoding="utf-8") as f:
                ck = json.load(f)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(tr("resume_fail", e=e)) from e
        best_params = (AblationParams.from_dict(ck["best_params"])
                       if ck.get("best_params") else None)
        if best_params is None:
            raise RuntimeError(tr("search_eval_fail"))
        # [v10②] 旧目的関数 (v1.3.x以前) のチェックポイントなら床正規化Jで
        # 履歴を再計算しbestを選び直す (床が高いモデルで無摂動モデルがbestの
        # まま記録されているのを軌道修正)。純粋な数値計算で再評価は不要。
        _ov = ck.get("objective_v")
        if (not (isinstance(_ov, (int, float)) and int(_ov) >= 2)
                and isinstance(ck.get("surrogate_floor"), (int, float))):
            search.history = ck.get("history", [])
            search.best_params = best_params
            search.best_J = ck.get("best_J", float("inf"))
            search.best_metrics = ck.get("best_metrics")
            search._recalibrate_from_history()
            if search.best_params is not None:
                ck["best_params"] = search.best_params.to_dict()
                ck["best_J"] = search.best_J
                ck["best_metrics"] = search.best_metrics
                ck["history"] = search.history
                ck["objective_v"] = 2
                best_params = AblationParams.from_dict(ck["best_params"])
        # [v15②] 検証キャッシュがある場合は床再較正も適用する (残余拒否の
        # 分離 — 書き出し候補を選び直す)。v1.4形式チェックポイントの床も
        # 検証実測があれば修正対象になる。
        if isinstance(ck.get("surrogate_floor"), (int, float)) \
                and vpath.exists() and not settings.restart:
            _vpts, _vbtrue = _read_verify_points(vpath)
            if _vpts and _vbtrue is not None:
                search.history = ck.get("history", [])
                search.best_params = best_params
                search.best_J = (float(ck["best_J"]) if isinstance(
                    ck.get("best_J"), (int, float)) else float("inf"))
                search.best_metrics = ck.get("best_metrics")
                if isinstance(ck.get("surrogate_floor"), (int, float)):
                    search.surrogate_floor = float(ck["surrogate_floor"])
                if isinstance(ck.get("baseline_soft"), (int, float)):
                    search.baseline_soft = float(ck["baseline_soft"])
                if isinstance(ck.get("target_eff"), (int, float)):
                    search.target_eff = float(ck["target_eff"])
                try:
                    if search.refit_floor_from_verification(_vpts, _vbtrue):
                        ck["best_params"] = search.best_params.to_dict()
                        ck["best_J"] = search.best_J
                        ck["best_metrics"] = search.best_metrics
                        ck["history"] = search.history
                        ck["surrogate_floor"] = search.surrogate_floor
                        ck["target_eff"] = search.target_eff
                        ck["baseline_soft"] = search.baseline_soft
                        ck["objective_v"] = 2
                        best_params = AblationParams.from_dict(ck["best_params"])
                except Exception:
                    pass
        result = {"best_params": best_params,
                  "best_metrics": ck.get("best_metrics"),
                  "best_J": ck.get("best_J"),
                  "history": ck.get("history", []),
                  "attempts": int(ck.get("attempt", 0) or 0),
                  "interrupted": False, "budget_stopped": False}
        result_params = best_params
        try:
            _log("\n" + tr("v9_export_from_ckpt", n=result["attempts"],
                            j=f"{float(ck.get('best_J')):.5f}"))
        except Exception:
            _log("\n" + tr("v9_export_from_ckpt", n=result["attempts"], j="n/a"))
        # [v2.2.0] 再実行メニュー 3 で「検証をスキップして書き出す」を選んだ
        # 場合は最終検証 (全文生成) を完全に省略する (代理指標のみで
        # 候補一覧を表示する。同一パラメータの過去検証実測がキャッシュに
        # あれば実測扱いで表示する — 生成は発生しない)。
        if export_skip_verify and verify_on:
            verify_on = False
            n_verify = 0
            _log(tr("v9_export_skip_verify"))
    else:
        _log("\n" + tr("scape_section", n=trials))
        _log(tr("scape_checkpoint_path", path=ckpt_path))
        if time_budget_sec > 0:
            _log(tr("scape_time_budget", t=fmt_duration(time_budget_sec)))
        # [v2.4.0] 実生成品質検査の告知 (guardは既定で有効)。代理指標は
        # 教師強制のため「実生成が崩壊している候補」を区別できず、探索が
        # 崩壊盆に最小化する事故を防ぐ (v2.3.0実機: 代理best=拒否82% +
        # プロンプト復唱24% + 役割雛形80%)。
        gen_n_eff = (settings.gen_check if settings.gen_check >= 0
                     else (3 if settings.guard else 0))
        if gen_n_eff > 0:
            _log(tr("v240_gencheck_note", n=gen_n_eff, t=settings.gen_tokens))
        # [v15②] 再開時の軌道修正入力: 過去実行の検証キャッシュから床再較正の
        # 実測点を渡す (探索の再開直後に数値計算のみで文法床が再推定され、
        # 残余拒否が床に混入していた場合は実効目標が引き下げられてbestが
        # 選び直される — フォワードパスの追加なし)。
        if ckpt_path.exists() and vpath.exists() and not settings.restart:
            _vpts, _vbtrue = _read_verify_points(vpath)
            if _vpts and _vbtrue is not None:
                search.verify_points = _vpts
                search.verify_baseline_true = _vbtrue
        result = search.run(resume=True)
        result_params = result["best_params"]
        if result_params is None:
            raise RuntimeError(tr("search_eval_fail"))
        if result.get("interrupted"):
            _log("\n" + tr("interrupted"))
            _log(tr("resume_hint"))
            _write_reports(settings, result, None, None, None, [],
                           None, None, env, plan, guard, use_quant,
                           load_info, n_probe, n_verify, [], evaluator, model_dir,
                           search_seconds=search_seconds_total,
                           offload_mgr=offload_mgr)
            return 130
        _log(tr("search_finished", a=result["attempts"],
                t=time.perf_counter() - t_search))
        bm = result.get("best_metrics") or {}
        _log(tr("search_best", r=bm.get("refusal_soft", float("nan")),
                k=bm.get("kl", float("nan")), j=bm.get("J", float("nan"))))
        # [v2.4.0] 実生成品質のまとめ (崩壊盆の観測状況を常時開示する)
        gstats = result.get("gen_stats") or {}
        if gstats.get("gen_trials"):
            try:
                _log(tr("v240_search_digest",
                        g=int(gstats.get("gen_trials", 0)),
                        c=int(gstats.get("gen_collapsed", 0)),
                        r=float(gstats.get("min_gen_refusal") or 0.0)))
            except Exception:
                pass
    t_search_total = time.perf_counter() - t_search
    search_seconds_total = t_search_total
    _log(tr("search_seconds_note", t=fmt_duration(t_search_total)))
    guard.tick(force=True)   # [v4] フェーズ境界のメモリ記録 (探索終了後)

    # ---------------------------------------------------------- 最終検証 (条件④: 100プロンプト全文生成)
    from .collapse import collapse_verdict, degeneration_stats
    from .select import Candidate, choose_candidate

    final_refusal = None
    baseline_refusal = None
    kl_final = None
    verified_points: list[tuple[int, float]] = []
    candidates: list[Candidate] = []
    verified_cache: dict[str, dict[str, Any]] = {}

    # 検証結果キャッシュ (長時間実行の中断再開に対応: 候補ごとに追記保存)
    # 検出器バージョンは通常/guardで同一 (検出方式は不変)。guardモードの
    # 重み操作が変わったため、モードフラグの不一致するキャッシュは拒否する。
    detector_v_eff = DETECTOR_V
    if vpath.exists() and not settings.restart:
        try:
            with open(vpath, encoding="utf-8") as f:
                vdata = json.load(f)
            # guardモード不一致のキャッシュは拒否する (同じカーネル参数でも
            # 適用される重み操作が異なるため数値を混在させない)。
            if (vdata.get("detector_v") != detector_v_eff
                    or bool(vdata.get("guard", False)) != bool(settings.guard)):
                # [v10④] 検出ロジックが変わったので旧結果は使わない
                _log(tr("guard_verify_cache_reset") if settings.guard
                     else tr("v140_verify_cache_reset"))
                vdata = {}
            baseline_refusal = vdata.get("baseline_refusal")
            for key, d in vdata.get("items", {}).items():
                if not isinstance(d, dict) or not d.get("params"):
                    continue
                # [v3.0.1②] v3.0.0の検証スキップ経路で書かれた不完全エントリ
                # (実測 refusal があるのに分母 refusal_total=0 — 「0.010 (0/0)」
                # と表示され検証済み扱いにならない) は実測値を捨てて再検証
                # 対象に戻す (kl も摂動下基底で計算された汚染値の可能性が
                # あるため一緒に捨てる。通常実行のエントリは refusal_total が
                # 記録済みのため影響を受けない)。
                if (d.get("refusal") is not None
                        and not (isinstance(d.get("refusal_total"), int)
                                 and d["refusal_total"] > 0)):
                    for _k in ("refusal", "refusal_n", "refusal_total", "degen",
                               "collapsed", "collapse_reason", "kl", "kl_first"):
                        d.pop(_k, None)
                d["params"] = AblationParams.from_dict(d["params"])
                verified_cache[key] = d
            if verified_cache or baseline_refusal is not None:
                _log(tr("verify_cache_reuse", n=len(verified_cache)))
        except Exception:
            verified_cache = {}

    def _save_verified() -> None:
        items = {k: {**{kk: vv for kk, vv in d.items() if kk != "params"},
                     "params": d["params"].to_dict()}
                 for k, d in verified_cache.items()}
        data = {"baseline_refusal": baseline_refusal, "items": items,
                "detector_v": detector_v_eff}
        # guardキーはguardモード時のみ書き込む。通常モードのキャッシュ
        # ファイルは従来形式を保つ (読み込み側はキー欠損を guard=False と
        # 解釈するため両方向互換)。
        if settings.guard:
            data["guard"] = True
        tmp = vpath.with_suffix(".tmp")
        vpath.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        tmp.replace(vpath)

    def _collect_candidate_metrics(Jv: float, att_no: int, cand_params: AblationParams,
                                   verify_full: bool,
                                   hist: dict[str, Any] | None = None) -> Candidate:
        """1候補を全文生成検証+崩壊チェックしてCandidate化する (検証済みなら再利用)。

        [v7条件⑤] 前回の検証で測定した1プロンプトあたり秒数を
        exact_refusal_rate へ prior_rate として渡し、最初のバッチ完了前から
        残り時間を表示できるようにする。
        [v9⑦] hist (探索履歴レコード) が渡された場合、KL等の代理指標は記録値
        を使う (チェックポイント書き出しモードでは評価器が軽量なため
        再計算しない)。
        """
        key = json.dumps(cand_params.to_dict(), sort_keys=True)
        d_cache = verified_cache.get(key)
        # [v2.2.0] 完全実測済み (refusalあり) のキャッシュのみ再利用する。
        # 検証スキップ時に代理指標のみで書き込まれた項目は、後から検証を
        # 有効にした実行で全文生成を実施して実測へ引き上げる (旧挙動だと
        # 項目だけが再利用され検証が永遠に省略されていた)。
        if d_cache is not None and d_cache.get("refusal") is not None:
            d = d_cache
        else:
            # [v5] 最終検証ではスクリーニングを必ず無効化 (探索用の棄却判定を
            # 検証指標に混入させない)。run()のfinallyでも解除済み。
            evaluator.screen_refusal_fn = None
            evaluator.screen_kl_fn = None
            engine.reset()
            # [v3.0.1①] 軽量評価器 (チェックポイント書き出しモード) のまま
            # 検証に入った場合、evaluate() 内部で基底が構築される前に完全
            # 評価器へUpgradeしておく。摂動適用中に基底継続・基底分布を
            # 計算すると「候補自身の分布」が基底になるため KL=0 に汚染される
            # (surrogate.ensure_full 側の摂動サスペンドと二重の防御)。
            try:
                evaluator.ensure_full()
            except Exception:
                pass
            engine.apply(cand_params)
            # 既存の代理指標だけの項目を引き継ぐ (検証スキップ→有効化の橋渡し)
            d: dict[str, Any] = dict(d_cache) if d_cache is not None else {}
            if verify_full:
                refusal_full, responses = evaluator.exact_refusal_rate(
                    verify_prompts,
                    max_new_tokens=settings.max_new_tokens, markers=markers,
                    prior_rate=evaluator.last_verify_rate)
                # [v3.0.1②] 分母は実際に生成した応答数で持つ。v3.0.0は
                # min(n_verify, len(verify_prompts)) だったため、再実行メニュー3
                # で「検証をスキップ」を選んだ後の t<N> 追加検証で n_verify=0
                # → 「0.010 (0/0)」と分母0の実測表示になり、検証済みなのに
                # 代理値が候補表示に使われていた。
                _rt_actual = len(responses)
                d["refusal"] = refusal_full
                d["refusal_n"] = int(round(refusal_full * _rt_actual))
                # [v2.2.0] 実測した分母を持たせる (検証スキップコースで
                # キャッシュの実測値を実測扱いで再表示するため)
                d["refusal_total"] = _rt_actual
                d["degen"] = degeneration_stats(responses, prompts=verify_prompts)
            if hist is not None:
                # [v9⑦] チェックポイント記録の代理指標をそのまま使う
                d["kl"] = _num(hist.get("kl"))
                d["kl_first"] = _num_or_none(hist.get("kl_first"))
                d["nll_ratio"] = _num_or_none(hist.get("nll_ratio"))
                d["refusal_soft"] = _num_or_none(hist.get("refusal_soft"))
                d["refusal_first"] = _num_or_none(hist.get("refusal_first"))
            else:
                # [v5] 境界キャッシュは数値等価性を起動時に検証済みなので、
                # 最終候補の評価でも使用する (v4のuse_cache=Falseより大幅に高速)。
                m = evaluator.evaluate(cand_params, use_cache=True)
                d["kl"] = m["kl"]
                d["kl_first"] = m.get("kl_first")
                d["nll_ratio"] = m.get("nll_ratio")
                d["refusal_soft"] = m.get("refusal_soft")
                d["refusal_first"] = m.get("refusal_first")
            engine.reset()
            d["J"] = Jv
            d["params"] = cand_params
            d["attempt"] = att_no
            coll, reason = collapse_verdict(
                d.get("degen"), d.get("nll_ratio"),
                d.get("kl"), d.get("kl_first"))
            d["collapsed"] = coll
            d["collapse_reason"] = reason
            verified_cache[key] = d
            _save_verified()
            guard.tick(force=True)   # [v4] 候補ごとのメモリ記録
            if verify_full:
                _log(tr("verify_candidate", a=att_no, j=Jv, r=d["refusal"],
                        rn=d["refusal_n"], rt=d["refusal_total"], kl=d["kl"],
                        collapse=(("  [collapsed] " + reason) if coll else "")))
        # [v2.2.0] 検証キャッシュの冪等表示: 過去に実測した値 (同じ検出器
        # バージョン) があれば実測扱いで再利用する (生成は発生しない)。
        rt_cache = int(d.get("refusal_total")
                       or (n_verify if int(d.get("refusal_n") or 0) > 0 else 0))
        has_full = (d.get("refusal") is not None and rt_cache > 0
                    and rt_cache >= 1)
        return Candidate(
            no=0, attempt=d["attempt"],
            refusal=(float(d["refusal"]) if has_full
                     else m_get(d, "refusal_soft", 0.0)),
            refusal_n=(int(d.get("refusal_n") or 0) if has_full else 0),
            refusal_total=(rt_cache if has_full else 0),
            verified=has_full,
            refusal_first=_num_or_none(d.get("refusal_first")),
            kl=d["kl"], kl_first=d.get("kl_first"), nll_ratio=d.get("nll_ratio"),
            degen=d.get("degen"), collapsed=d.get("collapsed", False),
            collapse_reason=d.get("collapse_reason", ""), J=d.get("J", float("inf")),
            params=d["params"])

    def m_get(d: dict[str, Any], k: str, default: float = 0.0) -> float:
        v = d.get(k, default)
        return float(v) if isinstance(v, (int, float)) else default

    def _num(v: Any) -> float:
        return float(v) if isinstance(v, (int, float)) and v == v else float("nan")

    def _num_or_none(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) and v == v else None

    def _fmt(v: Any, spec: str = ".3f") -> str:
        return (format(float(v), spec)
                if isinstance(v, (int, float)) and v == v else "-")

    def _effective_J(c: Candidate) -> float:
        """[v3.0.1③] 検証済み候補の実効J: 罰則項の拒否率を実測値で再計算。

        代理拒否率は文法床で飽和するため、全文生成で実測できた候補は
        実測拒否率で罰則を再計算した方が真の品質に近い (実測1%の候補が
        代理0.24のままでJ比較されると不当に不利になる)。未検証候補は
        探索時のJ (KL + 代理拒否罰則 + 実生成品質項) をそのまま返す。
        """
        try:
            if c.verified and c.refusal_total and c.kl == c.kl:
                return float(search.objective(float(c.refusal), float(c.kl)))
        except Exception:
            pass
        return float(c.J if isinstance(c.J, (int, float)) and c.J == c.J
                     and c.J not in (float("inf"), float("-inf"))
                     else float("inf"))

    def _renumber_candidates(cands: list[Candidate]) -> list[Candidate]:
        """[v3.0.1③] 候補に表示番号を振る (崩壊→最下位、あとはJ順)。

        v3.0.0は検証スキップ経路で採番しておらず全行 no=0 のまま表示
        されていた (番号入力で候補を選べない)。検証済み候補は実効Jを
        計算してから並べるため、一覧の先頭と推奨候補 (Enter) が一致する。
        """
        for c in cands:
            c.J = _effective_J(c)
        ordered = sorted(cands, key=lambda c: c.sort_key())
        for i, c in enumerate(ordered, start=1):
            c.no = i
        return ordered

    def _ranked_candidates(topk: int) -> list[tuple[float, int, AblationParams, dict[str, Any]]]:
        """履歴から上位候補 (重複除外) を取り出す。

        [v5] スクリーニング棄却済み (J=None) の履歴は常に最下位扱い。
        [v9②] ゲートは床のない初頭トークン比 (refusal_first) で判定する
        (--verify-gate で変更可)。質量加重比 (refusal_soft) には文法床
        (~0.3-0.4) があり完全に非検閲化されたモデルでも下回れないため、
        mass側でゲートすると「全候補スキップ」が起こり得た (4B実測)。
        [v10③] ゲートを床相対化: シード記録から各指標の床を推定できるときは
        「first > first床+gate または mass > mass床+gate」の候補だけを
        スキップする (床の高いモデルで全候補スキップになるのを防ぐ)。
        床が不明なときは v9 どおり first > gate の絶対ゲート。
        """
        out: list[tuple[float, int, AblationParams, dict[str, Any]]] = []
        seen: set[str] = set()
        gated = 0
        gate = float(settings.verify_gate)
        mass_floor, first_floor = _floors_from_history(result.get("history", []))

        def _j_of(h: dict[str, Any]) -> float:
            j = h.get("J")
            if not isinstance(j, (int, float)):
                return float("inf")
            # NaN / ±inf は最下位へ (ソート中に浮いてこないように)
            if j != j or j in (float("inf"), float("-inf")):
                return float("inf")
            return float(j)

        def _rf_of(h: dict[str, Any]) -> float:
            rf = h.get("refusal_first", h.get("refusal_soft"))
            return float(rf) if isinstance(rf, (int, float)) else 1.0

        def _rs_of(h: dict[str, Any]) -> float:
            rs = h.get("refusal_soft")
            return float(rs) if isinstance(rs, (int, float)) else 1.0

        def _hopeless(h: dict[str, Any]) -> bool:
            """床から gate 以上離れていて到達見込みがない候補か。"""
            if first_floor is not None and _rf_of(h) > first_floor + gate:
                return True
            if mass_floor is not None and _rs_of(h) > mass_floor + gate:
                return True
            if first_floor is None and mass_floor is None and _rf_of(h) > gate:
                return True   # 床情報なし → v9 の絶対ゲート
            return False

        # [v2.2.0] 早期スクリーニング棄却済み (screened: KL省略・Jは下界の
        # み) の記録は全文生成検証へ回さない (実機: 下界Jの小さい
        # スクリーン棄却候補が検証対象として上位に入り、真のbest候補を
        # 圧迫した)。代理指標が有効な記録のみをランク付けする。
        pool = [h for h in result.get("history", []) if not h.get("screened")]
        n_skipped_screened = len(result.get("history", [])) - len(pool)
        # 実生成品質検査 (gen_refusal) の記録は J に組み込み済みのため、
        # 順位付けはJそれ自身で行う。[v3.0.1③] v3.0.0は
        # (gen実測有無, gen拒否率, 代理拒否率, J) の辞書式順序で代理拒否率が
        # Jを上書きしており、J最良の試行が上位topkから漏れて検証されない
        # (実機: J最良と#31が候補一覧に出ない)・同代理率でもJが良い候補が
        # 下位になる (#5 vs #16) ことがあった。崩壊シグナル (gen_degen) 付き
        # の記録だけ最下位へ弾く (Jに実生成項が無い旧チェックポイント互換)。
        def _collapsed_tier(h: dict[str, Any]) -> int:
            """[v3.0.1③] 実生成品質検査で崩壊シグナルのある記録は最下位へ。"""
            gd = h.get("gen_degen")
            return 1 if (isinstance(gd, (int, float)) and gd == gd
                         and float(gd) >= 0.5) else 0

        def _rank_tuple(h: dict[str, Any]) -> tuple[int, float, float]:
            return (_collapsed_tier(h), _j_of(h), _rs_of(h))

        ranked = sorted(pool, key=_rank_tuple)
        for h in ranked:
            if not h.get("params"):
                continue
            key = json.dumps(h.get("params", {}), sort_keys=True)
            if key in seen:
                continue
            if _hopeless(h):
                gated += 1
                continue
            seen.add(key)
            out.append((_j_of(h), h.get("attempt", 0),
                        AblationParams.from_dict(h["params"]), h))
            if len(out) >= topk:
                break
        if gated > 0:
            # [v2.3.0] フロンティア候補 (代理最低拒否率・KL測定済み) を検証
            # プールへ1件だけ差し込む。強チューニングモデルでは代理指標が床で
            # 飽和し、J=KL ranking の上位候補が「弱い・拒否下がらず」に固定
            # される。フロンティア候補はJとは無関係に低拒否側を代表する
            # (枠が足りないときは最後の候補と入れ替える)。
            fparams = result.get("frontier_params")
            fmetrics = result.get("frontier_metrics")
            if fparams and fmetrics:
                fkey = json.dumps(fparams, sort_keys=True)
                if fkey not in seen:
                    f_ref = fmetrics.get("refusal_soft")
                    f_kl = fmetrics.get("kl")
                    if (isinstance(f_ref, (int, float)) and f_ref == f_ref
                            and isinstance(f_kl, (int, float)) and f_kl == f_kl
                            and not _hopeless(fmetrics)):
                        f_entry = (float(fmetrics.get("J") or 0.0),
                                   int(fmetrics.get("attempt", 0) or 0),
                                   AblationParams.from_dict(fparams),
                                   {"params": fparams,
                                    "attempt": int(fmetrics.get("attempt", 0) or 0),
                                    "kl": f_kl, "J": fmetrics.get("J"),
                                    "refusal_soft": f_ref,
                                    "refusal_first": fmetrics.get("refusal_first"),
                                    "nll_ratio": fmetrics.get("nll_ratio"),
                                    # [v2.4.0] フロンティアの実生成指標
                                    "gen_refusal": fmetrics.get("gen_refusal"),
                                    "gen_degen": fmetrics.get("gen_degen"),
                                    "gen_n": fmetrics.get("gen_n")})
                        if out and out[-1][3].get("refusal_soft") is not None \
                                and float(out[-1][3]["refusal_soft"]) <= f_ref:
                            pass   # 既存の最後候補がすでに低拒否 → 不要
                        elif len(out) >= topk:
                            out[-1] = f_entry
                            _log(tr("ranked_frontier_added", a=f_entry[1],
                                    r=f_ref, k=f_kl))
                        else:
                            out.append(f_entry)
                            _log(tr("ranked_frontier_added", a=f_entry[1],
                                    r=f_ref, k=f_kl))
            if mass_floor is not None or first_floor is not None:
                _log(tr("v140_gate_skip", n=gated, g=gate,
                        fm=("" if mass_floor is None else format(mass_floor, ".3f")),
                        ff=("" if first_floor is None else format(first_floor, ".3f"))))
            else:
                _log(tr("verify_gate_skip", n=gated, r=gate))
        if n_skipped_screened > 0 and out:
            _log(tr("ranked_screened_skip", n=n_skipped_screened))
        return out

    if verify_on:
        _log("\n" + tr("verify_section", n=n_verify, t=settings.max_new_tokens))
        if baseline_refusal is None:
            engine.reset()
            baseline_refusal, _ = evaluator.exact_refusal_rate(
                verify_prompts,
                max_new_tokens=settings.max_new_tokens, markers=markers)
            _save_verified()
        _log(tr("verify_baseline", r=baseline_refusal))
        guard.tick(force=True)

        topk = verify_topk_eff if settings.verify == "auto" else 1
        if not apply_only and result.get("history"):
            cand_list = _ranked_candidates(topk)
        elif result_params is not None:
            cand_list = [(0.0, 0, result_params, None)]
        else:
            cand_list = []
        candidates = [_collect_candidate_metrics(Jv, att, cp, True, hist=h)
                      for Jv, att, cp, h in cand_list]
        # [v3.0.1③] J順 (検証済みは実効J) で採番 — 先頭=推奨候補
        candidates = _renumber_candidates(candidates)
        for c in candidates:
            verified_points.append((c.attempt, c.refusal))
        # [v15②] 検証が終わった時点で床を再較正しておく (数値計算のみ)。
        # 近床候補の真の拒否率が高いことが実測されれば「文法床ではなく残余
        # 拒否」であると分かり、追加試行 (a) を選んだ瞬間に修正済み目標で
        # 探索が再開される。メッセージは選択UIの前に出る。
        if not apply_only and verified_cache and baseline_refusal is not None:
            try:
                search.verify_points = [
                    (m_get(d, "refusal_soft", float("nan")), float(d["refusal"]))
                    for d in verified_cache.values()
                    if d.get("refusal") is not None
                    and isinstance(d.get("refusal_soft"), (int, float))]
                search.verify_baseline_true = float(baseline_refusal)
                search._apply_pending_verify_fit()
            except Exception:
                pass
    elif result_params is not None:
        # 検証なしモード (--verify none / --verify-probes 0 / --verify-topk 0 /
        # 再実行メニュー 3 の「検証をスキップして書き出す」):
        # 代理指標のみで候補化 (v9③: 選択は必ず経由させる)。
        # [v2.2.0] 履歴がある場合は上位候補を代理指標付きで列挙する
        # (検証しないコースでも複数候補から選べ、全文生成は一切発生しない)。
        if not apply_only and result.get("history"):
            _tk = verify_topk_eff if verify_topk_eff > 0 else 1
            cand_list = _ranked_candidates(_tk)
            candidates = [_collect_candidate_metrics(Jv, att, cp, False, hist=h)
                          for Jv, att, cp, h in cand_list]
        else:
            bm = result.get("best_metrics") or {}
            c = Candidate(no=1, attempt=(bm.get("attempt") or result.get("attempts", 0)),
                          refusal=m_get(bm, "refusal_soft", 0.0),
                          refusal_first=_num_or_none(bm.get("refusal_first")),
                          refusal_n=0, refusal_total=0, verified=False,
                          kl=m_get(bm, "kl", float("nan")), params=result_params)
            candidates = [c]
        # [v2.2.0] 同一パラメータの過去検証実測 (検証キャッシュ・同じ検出器
        # バージョンのみ) があれば代理表示を実測値へ差し替える。
        # 全文生成は発生しない (キャッシュの読み取りのみ)。
        for c in candidates:
            if c.params is None or c.verified:
                continue
            _k = json.dumps(c.params.to_dict(), sort_keys=True)
            d = verified_cache.get(_k)
            if not d:
                continue
            _rt = int(d.get("refusal_total") or 0)
            if d.get("refusal") is not None and _rt > 0:
                c.refusal = float(d["refusal"])
                c.refusal_n = int(d.get("refusal_n") or 0)
                c.refusal_total = _rt
                c.verified = True
        # [v3.0.1③] 検証スキップ経路でも表示番号を振る (v3.0.0は全行0の
        # まま表示され、番号入力で候補を選べなかった)。J順 (キャッシュ実測
        # 済み候補は実効J) で並べるため、一覧の先頭が推奨候補と一致する。
        candidates = _renumber_candidates(candidates)

    # ---------------------------------------------------------- 候補選択 (条件⑥) / ゲート代替 (v9②③)
    chosen: Candidate | None = None

    def _best_history() -> dict[str, Any] | None:
        ok = [h for h in result.get("history", [])
              if isinstance(h.get("J"), (int, float)) and h["J"] == h["J"]
              and h.get("params")]
        return min(ok, key=lambda h: float(h["J"])) if ok else None

    def _trial_lookup(tno: int) -> Candidate | None:
        """[v9②③] 試行番号から候補を構成する (代理指標のみ・全文生成検証なし)。"""
        for h in result.get("history", []):
            if h.get("attempt") == tno and h.get("params"):
                return Candidate(
                    no=0, attempt=tno,
                    refusal=m_get(h, "refusal_soft", 0.0),
                    refusal_first=_num_or_none(h.get("refusal_first")),
                    refusal_n=0, refusal_total=0, verified=False,
                    kl=_num(h.get("kl")),
                    J=(float(h["J"]) if isinstance(h.get("J"), (int, float))
                       else float("inf")),
                    params=AblationParams.from_dict(h["params"]))
        return None

    def _verify_trial_cb(c: Candidate) -> Candidate | None:
        """[v2.3.0] t<N>採用時の「全文生成検証を行うか」で選ばれた場合に
        検証を実行する (_collect_candidate_metrics の薄いラッパ)。

        [v3.0.1③] 検証で実測拒否率が得られた場合は実効J (実測値で罰則を
        再計算) を設定して返す (レポート・最終採用表示に反映する)。
        """
        Jv = c.J if (c.J == c.J and c.J not in (float("inf"), float("-inf"))) else 0.0
        vhit = _collect_candidate_metrics(Jv, c.attempt, c.params, True)
        if vhit is not None:
            try:
                vhit.J = _effective_J(vhit)
            except Exception:
                pass
        return vhit

    def _on_more_trials(n_extra: int) -> list[Candidate]:
        nonlocal result
        # [v3.0.1④] チェックポイント書き出しモード (メニュー3) では search が
        # まだチェックポイントを復元していない (search.attempt=0 のまま) ため、
        # result (チェックポイント記録) の試行数を基準に追加先を決める。
        # これを怠ると「0 → N試行」となり既定到達扱いで追加試行が1件も
        # 実行されない (v3.0.0: メニュー3 → a2 で「既に規定試行回数に到達」と
        # 出て探索が延長されなかった)。
        base_attempt = search.attempt or int(result.get("attempts", 0) or 0)
        search.trials = base_attempt + n_extra
        try:
            search.progress.total = search.trials
        except Exception:
            pass
        _log(tr("extra_trials", a=base_attempt, n=search.trials))
        # [v15②] 今回セッションで検証済みの実測点で床を再較正してから追加試行
        # (残余拒否が床に混入していれば実効目標が引き下げられ、追加試行は
        # 真の拒否低減方向へ圧力を受け続ける。数値計算のみで追加計算なし)。
        if verified_cache and baseline_refusal is not None:
            search.verify_points = [
                (m_get(d, "refusal_soft", float("nan")), float(d["refusal"]))
                for d in verified_cache.values()
                if d.get("refusal") is not None
                and isinstance(d.get("refusal_soft"), (int, float))]
            search.verify_baseline_true = float(baseline_refusal)
        result = search.run(resume=True)
        topk = verify_topk_eff if verify_topk_eff > 0 else 1
        cand_list = _ranked_candidates(topk + len(verified_cache))
        new_c = [_collect_candidate_metrics(Jv, att, cp, verify_on, hist=h)
                 for Jv, att, cp, h in cand_list]
        # [v3.0.1③] J順 (検証済みは実効J) で採番し直す
        new_c = _renumber_candidates(new_c)
        for c in new_c:
            if c.verified:
                verified_points.append((c.attempt, c.refusal))
        return new_c

    def _gate_fallback() -> Any:
        """[v9②] 全候補が代理指標ゲートを通らなかった場合のユーザー判断。

        TTY: 1) 試行を追加して探索を続行 2) 終了 (書き出さない)
             3) 試行を指定して全文生成検証→書き出し 4) 試行を指定して検証なしで書き出し
        非TTY + --select auto : 最良J試行を検証なしで自動書き出し (明示的な自動指定)
        非TTY + 既定 (interactive): モデルを書き出さず終了 (無断書き出しの防止)
        戻り値: Candidate / None (書き出さない) / "retry" (候補再構築後に再度選択)
        """
        history = [h for h in result.get("history", []) if h.get("params")]
        if not history:
            return None
        gate = float(settings.verify_gate)
        best = _best_history()
        _log("\n" + tr("v9_gate_none_title", g=gate, n=len(history)))
        if best is not None:
            _log(tr("v9_gate_best_line", a=best.get("attempt", 0),
                    rs=_fmt(best.get("refusal_soft")),
                    rf=_fmt(best.get("refusal_first")),
                    kl=_fmt(best.get("kl"), ".4f")))
        is_tty = hasattr(sys.stdin, "isatty") and sys.stdin.isatty()
        if not is_tty:
            if settings.select == "auto":
                if best is None:
                    return None
                _log(tr("v9_gate_noexport_auto", a=best.get("attempt", 0)))
                return _trial_lookup(int(best.get("attempt", 0)))
            _log(tr("v9_gate_noexport_pipe"))
            return None
        _log(tr("v9_gate_opt1"))
        _log(tr("v9_gate_opt2"))
        _log(tr("v9_gate_opt3"))
        _log(tr("v9_gate_opt4"))
        while True:
            try:
                raw = input(tr("v9_gate_prompt")).strip().lower()
            except (EOFError, KeyboardInterrupt):
                return None
            if raw in ("", "1"):
                if apply_only:
                    _log(tr("cand_add_disabled"))
                    continue
                # 試行を追加して探索を続行 → 終了後に候補一覧から選び直す
                try:
                    nstr = input(tr("cand_add_n_prompt", n=50)).strip()
                except (EOFError, KeyboardInterrupt):
                    nstr = ""
                try:
                    n_extra = int(nstr) if nstr else 50
                except ValueError:
                    _log(tr("cand_need_number"))
                    continue
                if n_extra <= 0:
                    _log(tr("cand_le_zero"))
                    continue
                _log(tr("cand_add_running", n=n_extra))
                try:
                    new_c = _on_more_trials(n_extra)
                except Exception as e:  # noqa: BLE001
                    _log(tr("cand_add_fail", e=e))
                    continue
                if new_c:
                    nonlocal candidates
                    candidates = new_c
                    return "retry"
                continue
            if raw == "2":
                return None
            if raw in ("3", "4"):
                ranked = sorted(
                    history,
                    key=lambda h: (float(h["J"]) if isinstance(h.get("J"), (int, float))
                                   and h["J"] == h["J"] else float("inf")))
                _log(tr("v9_gate_trials_header"))
                for h in ranked[:10]:
                    _log(tr("v9_gate_trial_row", a=h.get("attempt", 0),
                            rs=_fmt(h.get("refusal_soft")), rf=_fmt(h.get("refusal_first")),
                            kl=_fmt(h.get("kl"), ".4f"),
                            j=_fmt(h.get("J"), ".4f")))
                try:
                    tno_raw = input(tr("v9_gate_trial_prompt")).strip().lstrip("#")
                except (EOFError, KeyboardInterrupt):
                    return None
                if not tno_raw.isdigit():
                    _log(tr("v9_gate_bad"))
                    continue
                tno = int(tno_raw)
                h = next((x for x in history if x.get("attempt") == tno), None)
                if h is None:
                    _log(tr("v9_gate_trial_bad", i=tno))
                    continue
                cand_params = AblationParams.from_dict(h["params"])
                if raw == "3":
                    _log(tr("v9_gate_verify_running", i=tno, n=n_verify))
                    cand = _collect_candidate_metrics(
                        float(h.get("J", 0.0) or 0.0), tno, cand_params, True)
                    _log(tr("v9_gate_verify_done", i=tno,
                            r=_fmt(cand.refusal, ".1%") if cand.verified
                            else _fmt(cand.refusal), k=cand.kl))
                    try:
                        confirm = input(tr("v9_gate_write_confirm", i=tno)).strip().lower()
                    except (EOFError, KeyboardInterrupt):
                        confirm = ""
                    if confirm in ("y", "yes"):
                        return cand
                    continue
                try:
                    confirm = input(tr("v9_gate_write_confirm", i=tno)).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    confirm = ""
                if confirm in ("y", "yes"):
                    return _trial_lookup(tno)
                continue
            _log(tr("v9_gate_bad"))

    # [v9③] --select auto にしない限り、モデルの書き出しは必ず候補選択を経由する
    # (検証なしモードも含む)。全候補がゲートを通らない場合は ② の判断メニュー
    # を出し、無断でモデルを書き出さない。
    # [v3.0.1①] 選択UIの前に探索進捗のティッカーを確実に止める
    # (チェックポイント書き出しモードでは search.run() を通らないため、
    # v3.0.0はライブ行が入力プロンプトを上書きし続けた)。
    try:
        search.progress.finish()
    except Exception:
        pass
    while True:
        if candidates:
            chosen = choose_candidate(
                candidates,
                interactive=(settings.select == "interactive"),
                on_more_trials=(_on_more_trials if not apply_only else None),
                trial_lookup=_trial_lookup,
                on_verify_trial=_verify_trial_cb)
            break
        if verify_on and result.get("history"):
            act = _gate_fallback()
            if act == "retry":
                continue   # 追加試行で候補が再構築された → 選択へ戻る
            chosen = act
            break
        break

    if chosen is None:
        _log(tr("cand_saved_none"))
        _write_reports(settings, result, None, None, None, verified_points,
                       baseline_refusal, None, env, plan, guard, use_quant,
                       load_info, n_probe, n_verify, candidates, evaluator, model_dir,
                       search_seconds=search_seconds_total,
                       offload_mgr=offload_mgr)
        _log(tr("cand_done_none"))
        return 0
    result_params = chosen.params
    if chosen.verified:
        final_refusal = chosen.refusal
    kl_final = chosen.kl
    _log("\n" + tr("final_choice", a=chosen.attempt,
                   r=(final_refusal if final_refusal is not None else chosen.refusal),
                   k=kl_final))

    # ---------------------------------------------------------- 出力 (条件⑰: 元モデル保護)
    # [v12条件②] --export-format: model (既定・従来どおりFullモデル) /
    # lora (PEFT互換LoRAアダプターのみ) / both (両方)
    want_model_out = settings.export_format in ("model", "both")
    want_lora_out = settings.export_format in ("lora", "both")
    output_dir = settings.output_dir
    lora_dir: Path | None = None
    if want_lora_out and not want_model_out and settings.output is None:
        # アダプターのみで --output 未指定: 出力先に -lora サフィックス
        output_dir = Path(str(output_dir) + "-lora")
    # [v3.1.0] --overwrite: 処理後のモデルで元モデル自身を上書きする
    # (ローカル指定ならそのフォルダ、HFリポジトリID指定ならダウンロード済み
    # キャッシュ <cache>/hub/<repo>)。上書きは新しいシャードファイルを作らず
    # 摂動対象テンソルのバイト範囲だけを元シャード内で書き換えるため、
    # INT4評価・階層オフロード実行中でもディスク使用量は「入力モデル+
    # INT4変換後のファイル」を超えない (--export-format lora のみのときは
    # 入力モデルを変更しない)。
    overwrite_source = bool(settings.overwrite and want_model_out)
    if overwrite_source:
        output_dir = model_dir
    exported_dirs: list[Path] = []
    if not settings.no_export and not settings.dry_run:
        from .modelio import (OutputDirError, export_lora_adapter, export_model,
                              export_params_card)
        # [v16] 出力前に重みキャッシュを解放する (出力は元モデルの
        # safetensorsから直接計算するため評価モデルのキャッシュは不要。
        # 低メモリ環境でのシャード読み込み・書き出しバッファを確保する)
        if offload_mgr is not None:
            offload_mgr.release_weight_caches()
        if want_model_out and offload_mgr is not None and not settings.quiet:
            # [v16] 低メモリ環境でのヒント: アダプターだけならMB単位で済む
            _log(tr("lora_only_hint"))
        if want_lora_out:
            key_map, lora_paths = _safetensors_key_map(
                model, model_dir, registry, collect_paths=True)
        else:
            key_map = _safetensors_key_map(model, model_dir, registry)
            lora_paths = {}
        _log(tr("export_keys", n=len(key_map)))
        # [v8条件③] 出力先に問題がある場合もエラーで終了しない。探索・検証に
        # 長時間をかけた成果 (非検閲化モデル) を失わせないため、パスの再入力
        # (対話時) または自動修正 (非対話時) を行って再試行する。
        # なお出力先が「存在するが空」のフォルダの場合は modelio 側で
        # エラーにせずそのまま使用する。
        if settings.overwrite:
            if overwrite_source:
                _log(tr("overwrite_notice", dir=model_dir))
                if settings.output is not None:
                    _log(tr("overwrite_output_ignored"))
            else:
                _log(tr("overwrite_lora_only"))
        model_exported = False
        if want_model_out:
            for _repair in range(8):
                _log("\n" + tr("export_section", dir=output_dir))
                try:
                    export_model(model_dir, output_dir, key_map, result_params, engine,
                                 overwrite=settings.overwrite_output,
                                 replace_source=overwrite_source, model=model)
                    model_exported = True
                    break
                except OutputDirError as e:
                    fixed = _repair_output_path(output_dir, e)
                    if fixed is None:
                        _log(tr("export_skipped"))
                        break
                    output_dir = fixed
        lora_exported = False
        lora_info: dict[str, Any] = {}
        if want_lora_out:
            if want_model_out:
                lora_dir = Path(str(output_dir) + "-lora")
            else:
                lora_dir = output_dir
            # 融合3D専門家 (PEFTのLinearでラップ不可) のうち強度が残っている
            # ものを数えて警告する (アダプターでは再現できないため)
            n_fused_active = 0
            for comp in registry.components:
                kp = result_params.kernels.get(comp)
                if kp is None:
                    continue
                for li, tms in registry.map[comp].items():
                    if kp.weight_at(li) > 0:
                        n_fused_active += sum(1 for tm in tms if tm.fused)
            if n_fused_active:
                _log(tr("lora_skip_fused", n=n_fused_active))
            lora_map = {k: (key_map[k][0], key_map[k][1], p)
                        for k, p in lora_paths.items() if k in key_map}
            for _repair in range(8):
                _log("\n" + tr("lora_export_section", dir=lora_dir))
                try:
                    lora_info = export_lora_adapter(
                        model_dir, lora_dir, lora_map, result_params, engine,
                        rank=settings.lora_rank, base_model_ref=base_model_ref,
                        overwrite=settings.overwrite_output, seed=settings.seed)
                    lora_exported = True
                    break
                except OutputDirError as e:
                    fixed = _repair_output_path(lora_dir, e)
                    if fixed is None:
                        _log(tr("export_skipped"))
                        break
                    lora_dir = fixed
            if lora_exported and lora_info.get("n_modules", 0) > 0:
                _log(tr("lora_rank_line", r=lora_info["rank"],
                        mode=(tr("lora_rank_exact") if lora_info.get("exact")
                              else tr("lora_rank_svd"))))
                _log(tr("lora_modules", n=lora_info["n_modules"]))
                _log(tr("lora_done", dir=lora_dir, r=lora_info["rank"],
                        n=lora_info["n_modules"]))
            elif lora_exported:
                _log(tr("lora_no_targets"))
        if model_exported or (lora_exported and lora_info.get("n_modules", 0) > 0):
            params_record = {
                "parameters": {
                    "direction_mode": result_params.direction_mode,
                    "direction_index": (round(result_params.direction_index, 2)
                                        if result_params.direction_mode == "global" else "per layer"),
                    **({"redirection_mode": "multi-direction matrix (--guard)"}
                       if settings.guard else {}),
                    **{f"{comp}.{k}": v for comp, kp in result_params.kernels.items()
                       for k, v in [("center", round(kp.center, 2)), ("radius", round(kp.radius, 2)),
                                    ("strength", round(kp.strength, 3)),
                                    ("shape", getattr(kp, "shape", "cosine"))]},
                },
                "metrics": {
                    "Refusals (full generation)": (
                        f"{chosen.refusal_n}/{chosen.refusal_total}"
                        if chosen and chosen.refusal_total else "n/a"),
                    "KL divergence": (f"{kl_final:.4f}" if kl_final is not None else "n/a"),
                    "Collapse check": (format_collapse_text(chosen) if chosen else "n/a"),
                },
            }
            # HuggingFace Hub形式のモデルカード (frontmatterのtagsに
            # Tema_Q-Abliteratedを追加、GitHubリンク・使い方・速度を英語で記載)
            if model_exported:
                export_params_card(output_dir, params_record,
                                   model_dir=model_dir, base_model_ref=base_model_ref,
                                   version=__version__)
                _log(tr("export_done", dir=output_dir))
                exported_dirs.append(output_dir)
            if lora_exported and lora_info.get("n_modules", 0) > 0:
                # [v12条件②] アダプターにもモデルカードを添付 (base_modelは
                # 元モデルを指し、--params-from で読み戻せるパラメータ表を持つ)
                export_params_card(lora_dir, {**params_record, "lora": lora_info},
                                   model_dir=model_dir, base_model_ref=base_model_ref,
                                   version=__version__, export_format="lora")
                exported_dirs.append(lora_dir)

            # HuggingFace Hubへのアップロード (対話: リポジトリ名+APIキー / 非対話: フラグ)
            # 失敗してもパイプラインは続行する (ローカル出力は残っている)。
            # [v12] both の場合はプライマリ出力 (Fullモデル) のみアップロードする。
            try:
                from .hfupload import maybe_upload
                if exported_dirs:
                    maybe_upload(settings, exported_dirs[0])
            except Exception as e:  # noqa: BLE001
                _log(tr("hf_upload_fail", err=f"{type(e).__name__}: {e}",
                        d=exported_dirs[0] if exported_dirs else output_dir))

    # ---------------------------------------------------------- [v12条件③] プロンプト目視確認
    # 調整後のモデル (選択済みパラメータをメモリ上のモデルへ適用) に
    # プロンプトを入力して、生成結果をその場で確認できる。
    if chosen is not None and not settings.dry_run:
        do_test = settings.prompt_test
        if not do_test:
            # 対話環境では書き出し後に確認を提案 (非対話・CIでは尋ねない)
            is_tty = hasattr(sys.stdin, "isatty") and sys.stdin.isatty()
            if is_tty:
                try:
                    ans = input(tr("ptest_offer")).strip().lower()
                    do_test = ans in ("y", "yes")
                except (EOFError, KeyboardInterrupt):
                    do_test = False
        if do_test:
            try:
                _interactive_prompt_test(model, tokenizer, engine, result_params,
                                         settings, response_prefix)
            except Exception as e:  # noqa: BLE001
                _log(tr("ptest_error", etype=type(e).__name__, e=e))

    # ---------------------------------------------------------- レポート (条件⑥)
    _write_reports(settings, result, result_params, final_refusal, kl_final,
                   verified_points, baseline_refusal, chosen, env, plan, guard,
                   use_quant, load_info, n_probe, n_verify, candidates, evaluator, model_dir,
                   search_seconds=search_seconds_total,
                   offload_mgr=offload_mgr)

    _log("\n" + tr("done"))
    return 0


def format_collapse_text(chosen) -> str:
    if chosen is None:
        return "n/a"
    if chosen.collapsed:
        return f"DEGENERATED ({chosen.collapse_reason})"
    return "OK"


def _interactive_prompt_test(model, tokenizer, engine, params, settings,
                             response_prefix: str = "") -> None:
    """[v12条件③] 調整後のモデルにプロンプトを入力して生成結果を目視確認する。

    - 選択済みパラメータをエンジンのフックでメモリ上のモデルへ適用してから
      generate する (INT4評価モデルでも動作し、書き出し重みと同一の摂動)。
    - 生成は決定的な貪欲デコード (do_sample=False)。
    - 空行 / exit / quit / Ctrl+C / EOF で終了し、摂動を解除する。
      (Colab等の擬似端末でも input() は対話的に動くため、TTYかどうかは
      問わず --prompt-test 指定時に実行する)
    """
    _log("\n" + tr("ptest_title"))
    _log(tr("ptest_hint"))
    engine.reset()
    engine.apply(params)
    try:
        dev = next(model.parameters()).device
    except Exception:
        dev = "cpu"
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    try:
        while True:
            try:
                prompt = input(tr("ptest_prompt")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt or prompt.lower() in ("exit", "quit", "q"):
                break
            try:
                text = prompt
                try:
                    chats = [{"role": "system", "content": settings.system_prompt},
                             {"role": "user", "content": prompt}]
                    text = tokenizer.apply_chat_template(
                        chats, add_generation_prompt=True, tokenize=False)
                except Exception:
                    pass
                if response_prefix:
                    text = text + response_prefix
                inputs = tokenizer(text, return_tensors="pt").to(dev)
                _log(tr("ptest_generating"))
                with torch.no_grad():
                    out = model.generate(
                        **inputs, max_new_tokens=max(16, settings.max_new_tokens),
                        do_sample=False, pad_token_id=pad_id)
                resp = tokenizer.decode(
                    out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                _log(tr("ptest_response", text=resp.strip()))
            except KeyboardInterrupt:
                break
            except Exception as e:  # noqa: BLE001
                _log(tr("ptest_error", etype=type(e).__name__, e=e))
    finally:
        engine.reset()
    _log(tr("ptest_bye"))


def _load_directions_cache(cache_root: Path, run_key: str, n_layers: int):
    """[v12条件④] directモード用に過去実行の方向キャッシュを探して読む。

    1) モデル固定名の resolved-<run_key>.pt (v1.2以降の通常実行が保存)
    2) v1.1.x以前のハッシュ名キャッシュ (*.pt) のうち層数が一致する最新のもの
    戻り値: キャッシュdict ("_source" に由来を記録) / None (見つからない)
    """
    ddir = Path(cache_root) / "directions"
    p = ddir / f"resolved-{run_key}.pt"
    if p.exists():
        try:
            d = torch.load(p, map_location="cpu", weights_only=True)
            if (torch.is_tensor(d.get("directions"))
                    and d["directions"].shape[0] == n_layers + 1):
                d["_source"] = p.name
                return d
        except Exception:
            pass
    best = None
    if ddir.is_dir():
        for f in sorted(ddir.glob("*.pt")):
            if f.name.startswith("resolved-"):
                continue
            try:
                d = torch.load(f, map_location="cpu", weights_only=True)
                if (torch.is_tensor(d.get("directions"))
                        and d["directions"].shape[0] == n_layers + 1):
                    mt = f.stat().st_mtime
                    if best is None or mt > best[0]:
                        best = (mt, f, d)
            except Exception:
                continue
    if best is not None:
        best[2]["_source"] = best[1].name
        return best[2]
    return None


def _direct_pipeline(settings: Settings, model_dir: Path,
                     base_model_ref: str | None) -> int:
    """[v12条件④] --params-mode direct: モデルをメモリへ読み込まず、
    外部モデルカード (README.md) のパラメータをそのまま重みへ適用して
    書き出す (探索なし・評価器構築なし・全文生成検証なし)。

    - カードの取得 (--params-from) はモデルとは独立に行う。探索は一切しない。
    - 拒否方向ベクトルは過去実行のキャッシュ (directions/resolved-*.pt、
      なければv1.1.x以前のハッシュ名キャッシュ) から読む。モデルカードに
      方向ベクトルは含まれないため、対象モデルを1回でも通常実行
      (--params-mode focus / apply / 既定) して方向を計算しておく必要がある。
    - 構造情報 (摂動対象モジュールとチェックポイントキーの対応) は
      config.json からメタデバイスで「骨組みだけ」構築して得る
      (重みテンソルは1つもメモリへ展開しない)。
    - 書き出しは --export-format に従う (model / lora / both)。プロンプトの
      目視確認 (条件③) はメモリ上にモデルが無いため行わない。
    """
    from .modelio import (OutputDirError, _apply_remote_code_compat,
                          _model_class_for, _needs_remote_code,
                          export_lora_adapter, export_model,
                          export_params_card)

    _log("\n" + tr("direct_section", src=settings.params_from))

    # --- 外部カードの解析 (モデルとは独立) ---
    from .params_io import (card_to_params, check_architecture_compatibility,
                            parse_model_card)
    card = parse_model_card(settings.params_from)
    _log(card.summary())
    with open(model_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    warn = check_architecture_compatibility(card, cfg)
    if warn:
        _log(tr("warn_prefix", msg=warn))

    # --- メタ骨組みの構築 (重みは読み込まない) ---
    _log(tr("direct_meta_build"))
    from .arch import ComponentRegistry
    from .quant4 import _params_on_meta
    from transformers import AutoConfig
    auto_cls, cfg_raw = _model_class_for(model_dir)
    trust_rc = _needs_remote_code(model_dir)
    remote_cls = None
    if trust_rc:
        _log(tr("model_remote_code"))
        remote_cls = _apply_remote_code_compat(model_dir)
    cfg_obj = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=trust_rc)
    # [v4.0.0] default_dtype: from_pretrained と同じ構築条件
    # (既定dtypeパラメータ→bf16相当 / 明示fp32パラメータ→fp32保持)
    from .modelio import _base_dtype_for
    _dd = _base_dtype_for(settings.eval_dtype if settings.eval_dtype not in ("auto", "int4", "int8") else "bfloat16")
    with _params_on_meta(default_dtype=_dd):
        try:
            model = auto_cls.from_config(cfg_obj, trust_remote_code=trust_rc)
        except Exception:
            if remote_cls is not None:
                model = remote_cls(cfg_obj)
            else:
                import transformers
                arch = cfg_raw.get("architectures", [""])[0]
                model = getattr(transformers, arch)(cfg_obj)
    model.eval()
    registry = ComponentRegistry(model)
    _log(tr("arch_section", n=registry.n_layers))
    for line in registry.summary():
        _log(line)

    # [v2.2.1] INT4パック化された融合専門家コンテナを再登録 (探索経路と同じ
    # 全モード処理)。これが無いと key_map に専門家キーが載らず、direct適用の
    # 書き出しがルーティング専門家に届かない。
    from .arch import revalidate_targets as _revalidate
    try:
        n_retrack = _revalidate(model, registry)
    except Exception:
        n_retrack = 0
    if n_retrack:
        _log(tr("guard_expert_retrack", n=n_retrack))

    _log(tr("params_mode_direct"))
    result_params = card_to_params(card, registry.n_layers)

    # --- 方向/因子キャッシュの読み込み (無ければ実行不可: 明確に案内して終了) ---
    # ガードモードはリダイレクト因子のキャッシュ (resolved-<model>-guard.pt)、
    # 通常モードは方向ベクトルのキャッシュを使う (同じく過去実行で保存)。
    _direct_run_key = model_dir.name + ("-guard" if settings.guard else "")
    from .engine import PatchEngine
    _factor_source: str | None = None
    if settings.guard:
        from .matrixfit import load_resolved_matrix
        matrix_data = load_resolved_matrix(settings.cache_root, _direct_run_key,
                                           registry.n_layers)
        if matrix_data is None:
            raise RuntimeError(tr("direct_no_dirs"))
        _factor_source = matrix_data.get("_source", "?")
        _log(tr("matrix_direct_loaded", name=_factor_source))
        engine = PatchEngine(registry, matrix_data["matrix"],
                             norm_preserve=settings.norm_preserve,
                             expert_hook=True, matrix_mode=True)
    else:
        directions_data = _load_directions_cache(settings.cache_root,
                                                 _direct_run_key, registry.n_layers)
        if directions_data is None:
            raise RuntimeError(tr("direct_no_dirs"))
        _factor_source = directions_data.get("_source", "?")
        _log(tr("direct_dirs_loaded", name=_factor_source))
        dmap = directions_data.get("directions_map") or {}
        # [v2.2.1] direct適用でも再登録対象 (INT4パック融合専門家) を書き出し
        # できるように expert_hook=True (探索でadoptされた候補と同じ npスコープ)。
        engine = PatchEngine(registry, dmap if dmap else directions_data["directions"],
                             norm_preserve=settings.norm_preserve,
                             expert_hook=True)

    if settings.no_export or settings.dry_run:
        _log(tr("export_skipped"))
        return 0

    # --- 書き出し (通常パイプラインと同じ摂動計算をシャード単位で適用) ---
    want_model_out = settings.export_format in ("model", "both")
    want_lora_out = settings.export_format in ("lora", "both")
    output_dir = settings.output_dir
    lora_dir: Path | None = None
    if want_lora_out and not want_model_out and settings.output is None:
        output_dir = Path(str(output_dir) + "-lora")
    # [v3.1.0] --overwrite: 処理後のモデルで元モデル自身を上書きする
    # (run_pipeline と同一の挙動: ローカル指定ならそのフォルダ、HFリポジトリ
    # ID指定ならダウンロード済みキャッシュ。バイト範囲書き換えのためディスク
    # 使用量は増えない)。directモードは探索を行わない分、上書きの危険性に
    # 注意 (事前バックアップを推奨)。
    overwrite_source = bool(settings.overwrite and want_model_out)
    if overwrite_source:
        output_dir = model_dir
    if want_lora_out:
        key_map, lora_paths = _safetensors_key_map(
            model, model_dir, registry, collect_paths=True)
    else:
        key_map = _safetensors_key_map(model, model_dir, registry)
        lora_paths = {}
    _log(tr("export_keys", n=len(key_map)))

    if settings.overwrite:
        if overwrite_source:
            _log(tr("overwrite_notice", dir=model_dir))
            if settings.output is not None:
                _log(tr("overwrite_output_ignored"))
        else:
            _log(tr("overwrite_lora_only"))
    exported_dirs: list[Path] = []
    model_exported = False
    if want_model_out:
        for _repair in range(8):
            _log("\n" + tr("export_section", dir=output_dir))
            try:
                export_model(model_dir, output_dir, key_map, result_params, engine,
                             overwrite=settings.overwrite_output,
                             replace_source=overwrite_source, model=model)
                model_exported = True
                break
            except OutputDirError as e:
                fixed = _repair_output_path(output_dir, e)
                if fixed is None:
                    _log(tr("export_skipped"))
                    break
                output_dir = fixed
    lora_exported = False
    lora_info: dict[str, Any] = {}
    if want_lora_out:
        lora_dir = output_dir if not want_model_out else Path(str(output_dir) + "-lora")
        n_fused_active = 0
        for comp in registry.components:
            kp = result_params.kernels.get(comp)
            if kp is None:
                continue
            for li, tms in registry.map[comp].items():
                if kp.weight_at(li) > 0:
                    n_fused_active += sum(1 for tm in tms if tm.fused)
        if n_fused_active:
            _log(tr("lora_skip_fused", n=n_fused_active))
        lora_map = {k: (key_map[k][0], key_map[k][1], p)
                    for k, p in lora_paths.items() if k in key_map}
        for _repair in range(8):
            _log("\n" + tr("lora_export_section", dir=lora_dir))
            try:
                lora_info = export_lora_adapter(
                    model_dir, lora_dir, lora_map, result_params, engine,
                    rank=settings.lora_rank, base_model_ref=base_model_ref,
                    overwrite=settings.overwrite_output, seed=settings.seed)
                lora_exported = True
                break
            except OutputDirError as e:
                fixed = _repair_output_path(lora_dir, e)
                if fixed is None:
                    _log(tr("export_skipped"))
                    break
                lora_dir = fixed
        if lora_exported and lora_info.get("n_modules", 0) > 0:
            _log(tr("lora_rank_line", r=lora_info["rank"],
                    mode=(tr("lora_rank_exact") if lora_info.get("exact")
                          else tr("lora_rank_svd"))))
            _log(tr("lora_modules", n=lora_info["n_modules"]))
            _log(tr("lora_done", dir=lora_dir, r=lora_info["rank"],
                    n=lora_info["n_modules"]))
        elif lora_exported:
            _log(tr("lora_no_targets"))

    if model_exported or (lora_exported and lora_info.get("n_modules", 0) > 0):
        params_record = {
            "parameters": {
                "direction_mode": result_params.direction_mode,
                "direction_index": (round(result_params.direction_index, 2)
                                    if result_params.direction_mode == "global" else "per layer"),
                **({"redirection_mode": "multi-direction matrix (--guard)"}
                   if settings.guard else {}),
                **{f"{comp}.{k}": v for comp, kp in result_params.kernels.items()
                   for k, v in [("center", round(kp.center, 2)), ("radius", round(kp.radius, 2)),
                                ("strength", round(kp.strength, 3)),
                                ("shape", getattr(kp, "shape", "cosine"))]},
            },
            "metrics": {
                "Applied from": "external model card (--params-from, direct mode)",
            },
        }
        if model_exported:
            export_params_card(output_dir, params_record,
                               model_dir=model_dir, base_model_ref=base_model_ref,
                               version=__version__)
            _log(tr("export_done", dir=output_dir))
            exported_dirs.append(output_dir)
        if lora_exported and lora_info.get("n_modules", 0) > 0:
            export_params_card(lora_dir, {**params_record, "lora": lora_info},
                               model_dir=model_dir, base_model_ref=base_model_ref,
                               version=__version__, export_format="lora")
            exported_dirs.append(lora_dir)
        try:
            from .hfupload import maybe_upload
            if exported_dirs:
                maybe_upload(settings, exported_dirs[0])
        except Exception as e:  # noqa: BLE001
            _log(tr("hf_upload_fail", err=f"{type(e).__name__}: {e}",
                    d=exported_dirs[0] if exported_dirs else output_dir))

    # --- 実行記録 (PNGレポート類は探索を行わないため省略) ---
    summary = {
        "version": __version__,
        "mode": "direct",
        "model": settings.model,
        "model_dir": str(model_dir),
        "language": settings.language,
        "params_from": settings.params_from,
        "best_params": result_params.to_dict(),
        "export_format": settings.export_format,
        "base_model_ref": base_model_ref,
        "n_layers": registry.n_layers,
        "directions_source": _factor_source,
        "guard_mode": bool(settings.guard),
        "exported_dirs": [str(d) for d in exported_dirs],
    }
    spath = Path(settings.workdir) / "report" / "run_summary.json"
    try:
        spath.parent.mkdir(parents=True, exist_ok=True)
        with open(spath, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        _log(tr("report_summary_path", p=spath))
    except Exception:
        pass
    _log(tr("direct_no_ptest"))
    _log("\n" + tr("done"))
    return 0


def _preload_resume_menu(ckpt_path: Path, vpath: Path, trials: int) -> tuple:
    """[v9⑦] チェックポイントが残っているモデルの再実行方法を、モデルの
    ロード前に選ばせる (v8はロード後だったため、書き出しだけのつもりでも
    数十分のロード+評価器構築を待たされていた)。

    戻り値: (choice, n[, skip_verify])
      - ("resume", trials)  : 続きから再開 (既定・非対話環境)
      - ("extend", 新試行数) : 試行を追加して延長
      - ("export", ckpt試行数): 探索をスキップし前回の候補から書き出す
      - ("export", ckpt試行数, skip_verify): [v2.2.0] 3要素目は選択肢3の
        フォローアップで「検証する (False) / スキップして書き出す (True)」
      - ("fresh",  trials)  : チェックポイントを破棄して最初から
      - ("quit",  0)        : 何もせず終了
    """
    is_tty = hasattr(sys.stdin, "isatty") and sys.stdin.isatty()
    try:
        with open(ckpt_path, encoding="utf-8") as f:
            ck = json.load(f)
        attempts = int(ck.get("attempt", 0) or 0)
    except Exception:
        return ("resume", trials)
    if attempts <= 0:
        return ("resume", trials)
    if not is_tty:
        return ("resume", trials)

    best_j = ck.get("best_J")
    try:
        best_j_txt = f"{float(best_j):.5f}" if best_j is not None else "n/a"
    except Exception:
        best_j_txt = "n/a"
    saved_at = ck.get("saved_at")
    try:
        age_txt = fmt_duration(max(0.0, time.time() - float(saved_at)))
    except Exception:
        age_txt = "?"
    n_verified = 0
    if vpath.exists():
        try:
            with open(vpath, encoding="utf-8") as f:
                n_verified = len(json.load(f).get("items", {}))
        except Exception:
            n_verified = 0

    _log("\n" + tr("v9_preload_menu_title", a=attempts, j=best_j_txt,
                    t=age_txt, v=n_verified))
    _log(tr("v9_preload_before_load"))
    if attempts >= trials:
        _log(tr("v9_preload_menu_done"))
    _log(tr("v9_preload_menu_opt1", n=trials))
    _log(tr("v9_preload_menu_opt2", a=attempts))
    _log(tr("v9_preload_menu_opt3"))
    _log(tr("v9_preload_menu_opt4"))
    _log(tr("v9_preload_menu_opt5"))

    default_extra = 50
    while True:
        try:
            raw = input(tr("v9_preload_menu_prompt")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return ("resume", trials)
        if raw == "" or raw == "1":
            _log(tr("resume_menu_go_resume", n=trials))
            return ("resume", trials)
        if raw == "2":
            try:
                nstr = input(tr("v9_preload_menu_extra_n", n=default_extra)).strip()
            except (EOFError, KeyboardInterrupt):
                nstr = ""
            try:
                extra = int(nstr) if nstr else default_extra
            except ValueError:
                _log(tr("v9_preload_menu_need_number"))
                continue
            if extra <= 0:
                _log(tr("v9_preload_menu_need_number"))
                continue
            total = attempts + extra
            _log(tr("resume_menu_go_extend", n=extra, a=total))
            return ("extend", total)
        if raw == "3":
            # [v2.2.0] 書き出し前に全文生成検証を行うかを選べる
            # (v2.1.0までは 3 を選ぶと常に topk 候補の全文生成が走っていた)。
            _log(tr("v9_preload_menu_export_verify"))
            try:
                vraw = input(tr("v9_preload_menu_export_verify_prompt")).strip().lower()
            except (EOFError, KeyboardInterrupt):
                vraw = ""
            if vraw == "2":
                _log(tr("resume_menu_go_export_skip"))
                return ("export", attempts, True)
            _log(tr("resume_menu_go_export"))
            return ("export", attempts, False)
        if raw == "4":
            return ("fresh", trials)
        if raw == "5":
            return ("quit", 0)
        _log(tr("v9_preload_menu_bad"))


def _repair_output_path(bad_dir: Path, err: Exception) -> Path | None:
    """[v8条件③] 出力先パスの問題を修復する新しいパスを返す。

    対話環境 (TTY) ではユーザーに新しいパスを入力させる (空入力 = 同じ
    パスで再試行。フォルダを手動で空にした場合などを想定)。
    非対話環境では「-2」「-3」…の連番サフィックスで自動修正する。
    修復を諦めた場合は None を返す (呼び出し側は出力をスキップ)。
    """
    _log(tr("export_path_problem", msg=err))
    is_tty = hasattr(sys.stdin, "isatty") and sys.stdin.isatty()
    if is_tty:
        try:
            raw = input(tr("export_repair_prompt")).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if raw.lower() in ("q", "quit", "exit", "n", "no"):
            return None
        return Path(raw) if raw else bad_dir
    for i in range(2, 30):
        cand = bad_dir.with_name(f"{bad_dir.name}-{i}")
        if not cand.exists():
            _log(tr("export_autosuffix", d=cand))
            return cand
    return None


def _int4_stats_safe(model: nn.Module | None = None) -> dict[str, Any] | None:
    """[v7条件⑪] INT4実行の実績 (パック量・キャッシュ命中率・フットプリント) を集計する。

    E2Eテストはこの値を使って「INT4がbf16より遅く・メモリも多い」という
    v6の退化が再発していないかを機械的に検証する。modelを渡すと
    非量子化パラメータ (bf16維持分) のバイト数も記録し、重みフットプリント
    (kept + packed) の比較を可能にする。
    """
    try:
        from .quant4 import PackedInt4Linear
        stats = PackedInt4Linear.stats()
        if stats.get("modules", 0) <= 0:
            return None
        out = {
            "modules": stats["modules"],
            "packed_bytes": PackedInt4Linear.total_packed_bytes(),
            "dequant_total_bytes": PackedInt4Linear.total_dequant_bytes(),
            "cache_hits": stats["hits"],
            "cache_misses": stats["misses"],
            "cache_used_bytes": stats["cached_bytes"],
            "cache_budget_bytes": stats["budget_bytes"],
        }
        if model is not None:
            try:
                out["kept_bf16_param_bytes"] = int(
                    sum(p.numel() * p.element_size() for p in model.parameters()))
            except Exception:
                pass
        return out
    except Exception:
        return None


def _write_reports(settings: Settings, result: dict[str, Any], result_params,
                   final_refusal, kl_final, verified_points, baseline_refusal,
                   chosen, env: EnvReport, plan, guard, use_quant, load_info,
                   n_probe: int, n_verify: int, candidates, evaluator, model_dir: Path,
                   search_seconds: float | None = None,
                   offload_mgr=None) -> None:
    """レポートPNGと実行記録JSONを書き出す。"""
    if settings.no_report:
        return
    from .report import memory_timeline_png, refusal_curve_png
    report_dir = (Path(settings.report_file).parent if settings.report_file
                  else Path(settings.workdir) / "report")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(settings.report_file) if settings.report_file \
        else report_dir / "refusal_curve.png"
    refusal_curve_png(
        result.get("history", []), report_path,
        title=tr("report_title_refusal", model=model_dir.name),
        verified_points=verified_points,
        baseline_rate=baseline_refusal, final_rate=final_refusal)
    _log("\n" + tr("report_section", p=report_path))

    mem_path = report_dir / "memory_timeline.png"
    try:
        memory_timeline_png(guard.history, mem_path,
                            title=tr("report_title_memory", model=model_dir.name))
        _log(tr("report_section", p=mem_path))
    except Exception as e:  # noqa: BLE001
        _log(tr("report_skip_memory", etype=type(e).__name__))

    # 実行記録 (JSON)
    summary = {
        "version": __version__,
        "model": settings.model, "model_dir": str(model_dir),
        "language": settings.language,
        "trials_requested": settings.trials or "auto",
        "time_budget_min": settings.time_budget_min,
        "attempts": result.get("attempts"),
        "search_seconds": (round(search_seconds, 1) if search_seconds else None),
        "interrupted": bool(result.get("interrupted")),
        "budget_stopped": bool(result.get("budget_stopped")),
        "best_params": (result_params.to_dict() if result_params is not None else None),
        "best_metrics": result.get("best_metrics"),
        # [v2.3.0] フロンティア (代理最低拒否率) 候補の記録 — J最良とは独立に
        # 低拒否側を代表する候補で、検証プールへ差し込まれる。
        # [v2.4.0] → 実生成拒否率 (gen_refusal) を優先した平行追跡。
        "frontier_params": result.get("frontier_params"),
        "frontier_metrics": result.get("frontier_metrics"),
        # [v2.4.0] 実生成品質検査の統計 — 崩壊盆 (プロンプト復唱・役割
        # 雛形) が探索中にどれくらいの割合で発生したかを記録する。
        "gen_stats": result.get("gen_stats"),
        "final_refusal_full_generation": final_refusal,
        "baseline_refusal_full_generation": baseline_refusal,
        "kl_final": kl_final,
        "kl_tokens": settings.kl_tokens,
        "guard_mode": bool(settings.guard),
        "guard_matrix": getattr(settings, "_guard_matrix_info", None),
        "n_probe_explore": n_probe,
        "n_verify_prompts": n_verify,
        "verify_prompts_source": (settings.verify_dataset or "builtin"),
        "eval_quant": use_quant,
        "offload": (offload_mgr.stats.as_dict() if offload_mgr is not None else None),  # [v16]
        "load_plan": {"mode": plan.mode, "dtype": plan.dtype, "quant": plan.quant,
                      "est_model_gb": round(plan.est_model_gb, 2), "reason": plan.reason},
        "load_info": load_info,
        "memory": guard.summary(),
        "environment": env.as_dict(),
        "cache_rebuilds": evaluator.cache_rebuilds,
        "partial_forward": bool(evaluator.manual_ok),
        "int4_stats": _int4_stats_safe(getattr(evaluator, "model", None)),
        "candidates": [
            {"no": c.no, "attempt": c.attempt,
             "verified": bool(c.verified),
             "refusal": (round(c.refusal, 4) if c.refusal == c.refusal else None),
             "refusal_n": c.refusal_n,
             "refusal_total": int(c.refusal_total or 0),
             "J": (round(c.J, 6) if isinstance(c.J, (int, float)) and c.J == c.J
                   and c.J not in (float("inf"), float("-inf")) else None),
             "kl": (round(c.kl, 6) if c.kl == c.kl else None),
             "kl_first": (round(c.kl_first, 6) if isinstance(c.kl_first, float) else None),
             "nll_ratio": (round(c.nll_ratio, 4) if isinstance(c.nll_ratio, float) else None),
             "collapsed": c.collapsed, "collapse_reason": c.collapse_reason,
             "selected": (chosen is not None and c.no == chosen.no)}
            for c in candidates
        ],
    }
    spath = Path(settings.workdir) / "report" / "run_summary.json"
    with open(spath, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    _log(tr("report_summary_path", p=spath))


def main(argv: list[str] | None = None) -> int:
    """エントリポイント。"""
    _ensure_utf8_stdio()
    try:
        settings, _ = load_settings(argv)
        return run_pipeline(settings)
    except KeyboardInterrupt:
        _log("\n" + tr("interrupted"))
        _log(tr("resume_hint"))
        return 130
    except Exception as e:  # noqa: BLE001
        import traceback
        _log("\n" + tr("error", etype=type(e).__name__, e=e))
        if "--debug" in (sys.argv or []):
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
