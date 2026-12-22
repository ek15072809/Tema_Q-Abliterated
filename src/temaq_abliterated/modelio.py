# -*- coding: utf-8 -*-
"""モデル入出力: ローカルディレクトリ/HuggingFace両対応の読み込みと、
safetensors直接ストリーミング書き出し (条件⑤⑳: 元モデルは絶対に上書きしない)。

[v3.1.0] ただし --overwrite 指定時 (明示的なオプトイン) のみ、摂動対象
テンソルのバイト範囲を元シャード内で直接書き換えて入力モデルを処理後の
モデルに上書きする (_export_model_inplace / _patch_shard_inplace)。

v3: トークナイザ読み込み時の transformers 警告「incorrect regex ... fix_mistral_regex=True」に対応。
ローカルの config.json に transformers_version がないと Mistral 以外のモデル
(Qwen等) でも誤検知される。fix_mistral_regex=True で「修正」するとプリトークナイザに
Mistral Split が前置されトークナイズが壊れるため、実際のプリトークナイザ型を確認して

- 本当にバグっている Mistral Split → fix_mistral_regex=True で修正
- それ以外 (ByteLevel 等) → 誤検知として警告を抑制 (fix=False)

のどちらかを行う。
"""

from __future__ import annotations

import gc
import io
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .envcheck import EnvReport
from .msg import tr

# 出力時にコピーするサイドカー (存在するものだけコピー)
SIDECAR_NAMES = [
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "tokenizer.model", "added_tokens.json",
    "preprocessor_config.json", "processor_config.json", "chat_template.json",
    "chat_template.jinja", "model_args.json", "spiece.model",
    "video_preprocessor_config.json",
    # 派生モデルは元モデルのライセンスを引き継ぐべきなので同梱する
    "LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "NOTICE",
]


def is_local_model(path_str: str) -> bool:
    """ローカルディレクトリとして有効なモデルかどうか。

    [v5] Mistralオリジナル配布形式 (params.json + consolidated-*.safetensors)
    のディレクトリも「ローカルモデル」として受け付け (読み込み前に
    mistralorig でHF形式へ変換される)。
    """
    p = Path(path_str)
    if not p.is_dir():
        return False
    if (p / "config.json").exists():
        return True
    from .mistralorig import is_mistral_original
    return is_mistral_original(p)


def _maybe_convert_mistral_original(model_dir: Path) -> Path:
    """[v5] Mistralオリジナル形式をHF形式へ変換する (該当しない場合は素通り)。

    変換先: 元ディレクトリの隣 「<名前>-hf」(既にあれば再利用)。
    元モデルは一切変更しない。戻り値: 読み込みに使うべきディレクトリ。
    """
    from . import mistralorig
    if not mistralorig.is_mistral_original(model_dir):
        return model_dir
    print(tr("mistralorig_detected"))
    out_dir = model_dir.parent / (model_dir.name + "-hf")
    if (out_dir / "config.json").exists():
        print(tr("mistralorig_reuse", dst=str(out_dir)))
    else:
        print(tr("mistralorig_converting", src=str(model_dir), dst=str(out_dir)))
        mistralorig.convert_mistral_original(model_dir, out_dir)
    mistralorig.ensure_loadable_model(out_dir)
    return out_dir


def resolve_model_dir(model_ref: str, cache_root: Path) -> Path:
    """モデル参照 (ローカルパス or HFリポジトリID) をローカルディレクトリへ解決する。

    HFリポジトリIDの場合はすべてのファイルを <cache_root>/hub/<repo> へダウンロードする
    (条件⑪: キャッシュはプロジェクトフォルダ内に集約)。
    [v5] 解決結果が Mistralオリジナル形式 (NemoChonk系) の場合は
    HF形式へ変換した隣ディレクトリを返す (変換は初回のみ)。
    """
    if is_local_model(model_ref):
        return _maybe_convert_mistral_original(Path(model_ref))

    # HuggingFaceリポジトリIDとして扱う
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError(tr("hub_missing")) from e

    if os.path.isdir(model_ref):
        raise RuntimeError(tr("dir_no_config", d=model_ref))

    target = cache_root / "hub" / model_ref.replace("/", "--")
    print(tr("model_hf_fetch", model=model_ref))
    print(tr("model_hf_cache", path=target))
    path = snapshot_download(
        repo_id=model_ref,
        local_dir=str(target),
        # 大きな安全保護ファイル (*.bin等) は使わないので除外して軽量化。
        # README.md/LICENSE は出力モデルのモデルカード (frontmatter・ライセンス
        # 継承) に必要なため同時に取得する。
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja",
                        "*.py", "README.md", "LICENSE", "LICENSE.md", "LICENSE.txt"],
    )
    return _maybe_convert_mistral_original(Path(path))


def _needs_remote_code(model_dir: Path) -> bool:
    """[v11] config.json が auto_map (リモートコード) を持つかどうか。

    例: XHToken/Spark-X2.6-4B (Spark2_5ForCausalLM) はモデル実装を
    リポジトリ内の .py ファイル (auto_map) として配布しているため、
    読み込みに trust_remote_code=True が必要になる。
    """
    try:
        with open(model_dir / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        return bool(cfg.get("auto_map"))
    except Exception:
        return False


# ------------------------------------------------ リモートコード互換 (v11.1)

#: transformers 4.x向けリモートコードの _tied_weights_keys (list形式) を5.x形式
#: (dict) へ変換する際の、入力埋め込み側のキー正規表現。5.xの展開機能
#: (get_expanded_tied_weights_keys) が実行時に対象パラメータ名から解決する。
_REMOTE_EMBED_KEY_RE = r"(?:.*\.)?(?:embed_tokens|embedding|tok_embeddings|wte)\.weight"

#: [v5.0.2] transformers 5.x の auto_docstring が ``print()`` で stdout へ直接
#: 出す docstring検証メッセージ ([ERROR] `x` is part of Y.forward's signature,
#: but not documented. ...) の識別子。
_AUTO_DOCSTRING_NOISE = "signature, but not documented"


class _suppress_auto_docstring_noise:
    """[v5.0.2] リモートコード取り込み時に transformers 5.x の auto_docstring
    が stdout へ直接 ``print()`` する「[ERROR] ... not documented」を抑制する。

    ``@auto_docstring`` デコレータ付きのリモートコード (例: ortexvortex/
    LFM3-1.7B-Agentic-Coding の modeling_lfm3.py) を import すると、
    forward の docstring に ``past_key_values`` 等の記載が無い旨が
    「[ERROR]」付きで stdout へ print される。これはモデル作者向けの開発
    支援メッセージであり、読み込み・推論・INT4化には一切影響しないが、
    重大なエラーに見えるため抑制する (v3のノイズ抑制方針と同一)。

    揮発性の素の print であるため warnings/logging のフィルタでは捕まえ
    られないので、stdout を一時差し替えて取得した行のうち、上記パターンに
    一致する行だけを落とし、それ以外 (「Detected latest last version...」等)
    はそのまま表示して抑制件数を1行で注記する。例外はそのまま伝播する。
    """

    def __enter__(self):
        self._buf = io.StringIO()
        self._saved = sys.stdout
        sys.stdout = self._buf
        return self

    def __exit__(self, exc_type, exc, tb):
        sys.stdout = self._saved
        try:
            lines = [ln for ln in self._buf.getvalue().splitlines() if ln.strip()]
            n_noise = 0
            for ln in lines:
                if _AUTO_DOCSTRING_NOISE in ln:
                    n_noise += 1
                else:
                    print(ln, file=self._saved)
            if n_noise:
                print(tr("remote_docstring_noise", n=n_noise), file=self._saved)
        except Exception:
            pass
        return False



def _make_mask_compat_wrapper(fn):
    """transformers 4.x向けリモートコードのマスク生成呼び出しを吸収するラッパ。

    4.x時代の引数名 (input_embeds) と 5.xの引数名 (inputs_embeds)、および
    5.xで廃止された cache_position の差異をリトライで吸収する。
    現在のtransformersがそのまま受け付ける呼び出しは最初の試行で成功する
    ため、挙動は一切変わらない (パススルー)。
    """
    def _wrap(**kwargs):
        try:
            return fn(**kwargs)
        except TypeError:
            kw = dict(kwargs)
            if "input_embeds" in kw and "inputs_embeds" not in kw:
                kw["inputs_embeds"] = kw.pop("input_embeds")
            try:
                return fn(**kw)
            except TypeError:
                kw.pop("cache_position", None)
                return fn(**kw)
    _wrap.__name__ = getattr(fn, "__name__", "mask")
    _wrap._tqa_compat = True
    return _wrap


def _apply_remote_code_compat(model_dir: Path):
    """[v11.1] auto_map (リモートコード) モデルを現在のtransformersで読み込める
    ようにする互換シムを適用する (メモリ上のクラスのみ。配布ファイルは不変)。

    transformers 4.x向けに書かれたリモートコードには、5.xで読み込み・実行の
    両方を失敗させる2つの非互換がある (XHToken/Spark-X2.6-4B で実際に確認):

      1. _tied_weights_keys が list (4.x形式) → 5.xは dict を期待する。
         post_init() 内の tied_mapping.keys() で
         ``'list' object has no attribute 'keys'`` が発生し、from_config /
         from_pretrained / 直接構築のすべてが失敗する。
      2. create_causal_mask / create_sliding_window_causal_mask の引数名
         (input_embeds → inputs_embeds、cache_position 廃止) → forward時の
         全経路で TypeError が発生する。

    本関数は auto_map からモデルクラスを解決し、(1) を list→dict 変換、
    (2) をモジュール名前空間のラップで吸収する。変換が不要な形式
    (5.x向けリモートコード等) の場合は何も変更しない。

    [v5.0.1] 戻り値を (クラス, エラー) に変更した: リモートコード自体の
    読み込み (依存解決) に失敗した場合 (例: nemotron_h系リモートコードの
    mamba-ssm必須 ImportError) はエラーを投げず (cls=None, err=例外) を
    返し、呼び出し側がネイティブ実装へのフォールバックを判断できる
    ようにする。auto_map にモデル参照が無い場合は (None, None)。
    """
    try:
        model_dir = Path(model_dir)
        with open(model_dir / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        auto_map = cfg.get("auto_map") or {}
        ref = None
        for key in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"):
            if auto_map.get(key):
                ref = auto_map[key]
                break
        if not ref:
            return None, None
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        try:
            # [v5.0.2] import 時に auto_docstring が素の print で出す docstring
            # 検証の「[ERROR] ...」(動作に影響しない) を stdout 差し替えで抑制
            with _suppress_auto_docstring_noise():
                model_cls = get_class_from_dynamic_module(
                    ref, str(model_dir), trust_remote_code=True)
        except TypeError:
            # 古いtransformers (4.x) は trust_remote_code 引数を持たない
            try:
                with _suppress_auto_docstring_noise():
                    model_cls = get_class_from_dynamic_module(ref, str(model_dir))
            except Exception as e:  # noqa: BLE001
                return None, e
        except Exception as e:  # noqa: BLE001
            # [v5.0.1] リモートコードの読み込み失敗 (mamba-ssm等の依存不足
            # ImportError を含む) を上位へ報告する
            return None, e
    except Exception as e:  # noqa: BLE001
        return None, e

    # (1) _tied_weights_keys: 4.x形式 (list) → 5.x形式 (dict, 実行時展開)
    try:
        tk = getattr(model_cls, "_tied_weights_keys", None)
        if isinstance(tk, list) and tk:
            new_map = {k: _REMOTE_EMBED_KEY_RE for k in tk
                       if isinstance(k, str) and k.endswith(".weight")}
            if new_map:
                model_cls._tied_weights_keys = new_map
    except Exception:
        pass

    # (2) マスク生成関数の引数互換 (モジュール名前空間をラップ)
    try:
        module = sys.modules.get(model_cls.__module__)
        if module is not None:
            for fname in ("create_causal_mask", "create_sliding_window_causal_mask"):
                fn = getattr(module, fname, None)
                if callable(fn) and not getattr(fn, "_tqa_compat", False):
                    setattr(module, fname, _make_mask_compat_wrapper(fn))
    except Exception:
        pass

    # (3) [v4.0.0] リモートコードが参照する旧来の出力クラス名の互換。
    # リモートコードが別バージョンのtransformers向けに書かれていると、
    # ``from transformers.models.X import modeling_X as hf`` の名前空間上で
    # 旧来の ``<Arch>ModelOutputWithPast`` 等を参照して
    # AttributeError になる (SenseNova-Loop-9B の modeling_sensenova_loop.py
    # が hf.Qwen3_5ModelOutputWithPast を参照して実際に発生)。
    # リファレンスを走査し、ホスト側モジュールに存在しない出力クラス名には
    # 現在の等価クラス ( BaseModelOutputWithPast 等) をエイリアス挿入する。
    try:
        _patch_legacy_output_aliases(model_cls)
    except Exception:
        pass

    # (4) [v4.0.0] 旧引数名キャッシュ (past_key_values) と新引数名 ``cache``
    # の衝突互換。旧バージョン向けのリモートコードが forward で
    # ``past_key_values=...`` を明示渡しすると、現在のtransformersは親クラス
    # から ``cache=...`` (新名) を **kwargs へ混入してくる。子モジュールの
    # deprecate シムは「新名 cache を優先」するため明示渡しした古い名前の
    # ラッパ (Loop/MHC の _VisitCache 等) が無視され、同一物理レイヤの
    # 複数訪問が同一KVスロットへ二重に追記されて
    # 「The size of tensor a (222) must match the size of tensor b (111)」
    # でクラッシュする (SenseNova-Loop-9B で実際に発生)。
    # リモートコード内の「past_key_values を明示引数に持ち **kwargs も受け
    # 取る」forward をラップし、kwargs 内のキャッシュ系キーを除去する
    # (当該 forward は自分でキャッシュを管理するため安全)。
    try:
        _patch_remote_cache_kwarg_collision(model_cls)
    except Exception:
        pass
    return model_cls, None


def _native_config_fallback(model_dir: Path):
    """[v5.0.1] リモートコード (auto_map) が現在の環境で読み込めないモデルを
    transformers内蔵 (ネイティブ) 実装の設定で読み直す。

    背景: nemotron_h系 (Nemotron-Labs-Cascade-3等) のリポジトリは実装を
    リモートコード (modeling_nemotron_h.py) として配布しており、その冒頭は
    ``mamba-ssm`` を無条件で要求する (ImportError)。mamba-ssm非導入環境
    (Windows・CPU環境等) ではfrom_config/from_pretrainedの両方が必ず
    失敗する。transformers 5.xはネイティブ実装を内蔵しており、Mamba2層も
    mamba-ssm無しで動く (PyTorch実装に自動フォールバック) ため、設定
    (config.json) だけネイティブ側で読み直せば全機能が利用できる。

    リモートコードの設定クラス (4.x系) は ``layers_block_type`` を旧命名
    ("mamba"/"attention") で返すため、ネイティブ実装に渡すと
    ``MIXER_TYPES['mamba']`` の KeyError になる。ネイティブ設定クラスは
    同じconfig.jsonの ``hybrid_override_pattern`` を新命名
    ("linear_attention"/"full_attention") に変換するため、本関数の戻り値を
    使えばネイティブ実装を正しく構築できる。

    戻り値: ネイティブ設定 (auto_map除去済み)。当該 model_type のネイティブ
    実装が存在しない (古いtransformers等) 場合は None (従来どおりリモート
    経路のエラーとして扱われる)。
    """
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
        # from_config / from_pretrained が auto_map 経由でリモート実装を
        # 解決し直さないように確実に外す (リモート読み込み失敗の無限再試行
        # 防止。config.json自体は変更しない)。
        try:
            cfg.auto_map = {}
        except Exception:
            pass
        return cfg
    except Exception:
        return None


def _patch_remote_cache_kwarg_collision(model_cls) -> int:
    """リモートコードの forward 群から kwargs 経由の cache 系キー衝突を除去する。"""
    import inspect as _inspect

    module = sys.modules.get(model_cls.__module__)
    if module is None:
        return 0
    from torch import nn as _nn

    n_patched = 0
    for name in list(vars(module)):
        obj = getattr(module, name, None)
        if not (isinstance(obj, type) and issubclass(obj, _nn.Module)):
            continue
        fwd = getattr(obj, "forward", None)
        if not callable(fwd) or getattr(fwd, "_tqa_cache_pop", False):
            continue
        try:
            sig = _inspect.signature(fwd)
        except (TypeError, ValueError):
            continue
        params = list(sig.parameters.values())
        has_pkv = any(p.name == "past_key_values" for p in params)
        has_var_kw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in params)
        if not (has_pkv and has_var_kw):
            continue

        def _wrap(fwd=fwd, named=frozenset(sig.parameters)):
            def forward(self, *args, **kwargs):
                # 衝突するのは「呼び出し側が **kwargs 経由で混入してくる名前」だけ。
                # 元のforwardが名前付き引数 (cache= 等) として受け取るものは
                # そのまま透過する (strippingすると正常なキャッシュ経路を壊す)。
                for k in ("cache", "cache_params", "past_key_values"):
                    if k in kwargs and k not in named:
                        kwargs.pop(k, None)
                return fwd(self, *args, **kwargs)
            forward._tqa_cache_pop = True
            forward.__name__ = getattr(fwd, "__name__", "forward")
            forward.__doc__ = getattr(fwd, "__doc__", None)
            return forward
        obj.forward = _wrap()
        n_patched += 1
    return n_patched


#: 旧来の接尾辞 → 現在の等価出力クラス名 (ホストモジュールから解決する)
_LEGACY_OUTPUT_SUFFIXES: list[tuple[str, str]] = [
    ("BaseModelOutputWithPooling", "BaseModelOutputWithPooling"),
    ("SequenceClassifierOutputWithPast", "SequenceClassifierOutputWithPast"),
    ("CausalLMOutputWithPast", "CausalLMOutputWithPast"),
    ("ModelOutputWithPast", "BaseModelOutputWithPast"),
    ("ModelOutput", "ModelOutput"),
]


def _patch_legacy_output_aliases(model_cls) -> None:
    """リモートコード内の ``<alias>.<Name>`` 参照のうち、ホストモジュールに
    存在しない出力クラス名に等価クラスのエイリアスを設定する。
    """
    import inspect as _inspect
    import importlib as _importlib
    import re as _re

    module = sys.modules.get(model_cls.__module__)
    if module is None:
        return
    try:
        path = _inspect.getsourcefile(module)
        if path is None:
            return
        with open(path, encoding="utf-8", errors="replace") as f:
            src = f.read()
    except Exception:
        return

    # ``from transformers.models.x[.y] import modeling_z as <alias>`` を列挙
    hosts: list[tuple[str, Any]] = []
    for m in _re.finditer(
            r"from\s+(transformers[\w\.]*)\s+import\s+([\w\.]+)\s+as\s+(\w+)", src):
        host_path, leaf, alias = m.group(1), m.group(2), m.group(3)
        try:
            host = _importlib.import_module(f"{host_path}.{leaf}"
                                             if not host_path.endswith(leaf) else host_path)
        except Exception:
            continue
        hosts.append((alias, host))

    for alias, host in hosts:
        refs = set(_re.findall(rf"\b{alias}\.(\w+)", src))
        for ref in refs:
            if hasattr(host, ref):
                continue   # 現在のバージョンに存在する (互換不要)
            for suffix, target in _LEGACY_OUTPUT_SUFFIXES:
                if ref.endswith(suffix):
                    tgt = getattr(host, target, None)
                    if tgt is not None:
                        setattr(host, ref, tgt)
                    break


# ---------------------------------------------------------------- トークナイザ (v3)

def _inspect_pretokenizer(model_dir: Path) -> str:
    """tokenizer.json のプリトークナイザ型を実際に確認する。

    戻り値: "mistral_split_buggy" / "mistral_split_fixed" / "bytelevel" /
            "sequence:..." / "metaspace" / "split" / "other" / "unknown"
    """
    tj = model_dir / "tokenizer.json"
    if not tj.exists():
        return "unknown"
    try:
        with open(tj, encoding="utf-8") as f:
            data = json.load(f)
        pt = data.get("pre_tokenizer") or {}
        t = pt.get("type", "")
        if t == "Sequence":
            first = (pt.get("pre_tokenizers") or [{}])[0].get("type", "")
            return "sequence:" + first if first else "sequence"
        if t == "Split":
            pat = str((pt.get("pattern") or {}).get("Regex", ""))
            # 誤った古い Mistral パターン (スペース区切りの単語を丸呑みする)
            # に特徴的な断片かどうかで判定
            if "[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]" in pat:
                return "mistral_split_fixed"
            return "split"
        if t:
            return t.lower()
        return "other"
    except Exception:
        return "unknown"


def load_tokenizer_quiet(model_dir: Path, verbose: bool = True):
    """トークナイザを読み込む (transformersの誤検知警告を適切に処理して)。

    transformers 5.x はローカルの config.json に transformers_version がない場合、
    Mistral 以外のトークナイザ (Qwen等) にも「incorrect regex →
    fix_mistral_regex=True を推奨」する警告を出すことがある。実際のプリ
    トークナイザを確認し、
    - 本当に Mistral 系のバグった Split の場合のみ fix を適用
    - それ以外は fix=False を明示して警告を抑制 (誤検知)
    """
    from transformers import AutoTokenizer

    pt_kind = _inspect_pretokenizer(model_dir)
    try:
        with open(model_dir / "config.json", encoding="utf-8") as f:
            model_type = json.load(f).get("model_type", "")
    except Exception:
        model_type = ""
    is_mistral_family = any(m in model_type.lower() for m in
                            ("mistral", "voxtral", "pixtral"))
    apply_fix = is_mistral_family and pt_kind in ("split", "sequence:Split")

    # [v11] auto_map (リモートコード) を持つモデルはtrust_remote_codeで読む
    trust_rc = _needs_remote_code(model_dir)
    if trust_rc:
        print(tr("model_remote_code"))
    try:
        tok = AutoTokenizer.from_pretrained(
            str(model_dir), trust_remote_code=trust_rc,
            fix_mistral_regex=True if apply_fix else False)
    except TypeError:
        # fix_mistral_regex 非対応の古いtransformers (trust_remote_codeは維持)
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trust_rc)
    except Exception:
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trust_rc)

    if verbose:
        if apply_fix:
            print(tr("tok_regex_fixed"))
        else:
            print(tr("tok_regex_false_positive"))
    return tok


def _base_dtype_for(dt: str) -> torch.dtype:
    """評価dtype名からベースのtorch dtypeへ変換する (int4/int8はbf16)。"""
    if dt in ("int4", "int8"):
        return torch.bfloat16
    return getattr(torch, dt)


def _cuda_smoke_forward(model, ids, device) -> tuple[Any, bool]:
    """[v2.3.0] スモークフォワード (cuDNNエンジン不整合の自動検出つき)。

    一部のGPU世代 (compute capability < 8 等) や空きVRAMの少ない環境では、
    cuDNNが該当カーネルの起動を拒み
    "GET was unable to find an engine to execute this computation"
    でフォワードが落ちる (bf16/fp16のconvなど。dtypeに依存せず再現する)。
    この場合 torch.backends.cudnn.enabled=False にして (PyTorchの参照実装に
    降りる) 再試行し、成功したらその設定をプロセス全体で維持する (探索中の
    全forwardが同じ条件で動く。再試行しないと読み込み直後の.forwardで
    必ず落ち、dtypeフォールバックでも回復しない)。

    戻り値: (出力テンソル, cudnn無効化で成功したか)。
    """
    try:
        with torch.no_grad():
            out = model(**ids, use_cache=False)
        return out, False
    except RuntimeError as e:
        msg = str(e)
        if ("GET was unable" not in msg) and ("engine to execute" not in msg):
            raise
        torch.backends.cudnn.enabled = False
        try:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception:
            pass
        with torch.no_grad():
            out = model(**ids, use_cache=False)
        return out, True


def load_model(model_dir: Path, env: EnvReport, eval_dtype: str, device: str) -> nn.Module:
    """モデルを読み込む。dtypeは候補順にフォールバックし、動作確認してから確定する。

    [v16] オフロード実行時は cli から device="cpu" を渡してCPUへ一括読み
    させ、配置 (OffloadManager.place) を後で行う。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .envcheck import suppress_library_noise
    suppress_library_noise()   # import後にハンドラへノイズフィルタを接続

    candidates: list[str] = []
    if eval_dtype == "auto":
        if device.startswith("cuda"):
            # [v2.3.0] compute capability < 8 のGPU (T4等) ではbf16カーネルの
            # サポートが粗く (conv等はcuDNNが拒否)、fp16が実質1st choiceに
            # なる。cc8+は従来どおりbf16優先。
            cap = (torch.cuda.get_device_capability()[0]
                   if torch.cuda.is_available() else 0)
            if cap < 8:
                candidates = ["float16", "bfloat16", "float32"]
            else:
                candidates = ["bfloat16", "float16", "float32"]
        else:
            candidates = ["bfloat16", "float32"]
    else:
        candidates = [eval_dtype]

    # [v6] int4/int8は「量子化評価」の指定なのでベースはbf16で読み込み、
    # 呼び出し側 (build_int4/int8_eval_model) で量子化する
    # [v11.1] auto_map (リモートコード) モデルは読み込み前に互換シムを適用する
    # (transformers 4.x向けリモートコードを5.x環境でも読めるようにする)
    trust_rc = _needs_remote_code(model_dir)
    remote_err = None
    if trust_rc:
        print(tr("model_remote_code"))
        _remote_cls, remote_err = _apply_remote_code_compat(model_dir)
    if trust_rc and _remote_cls is None and remote_err is not None \
            and _native_config_fallback(model_dir) is not None:
        # [v5.0.1] リモートコード自体が読み込めない (mamba-ssm等の依存不足)
        # 場合、from_pretrained は全dtype候補で同一のImportErrorで必ず失敗する。
        # transformers内蔵実装で読めるモデルなら、自前のテンソル割当て経路
        # (ストリーミングローダの量子化なしモード) で一括読みする —
        # この経路はチェックポイント鍵のルート接頭辞差し替え (nemotron_h系の
        # NeMo形式 backbone.* → ネイティブ実装の model.*) にも対応しており、
        # from_pretrained (鍵名は解決しない) では代替できない。
        print(tr("model_remote_broken", etype=type(remote_err).__name__,
                 e=remote_err))
        last_error: Exception | None = None
        model = None
        for dt in candidates:
            try:
                model, _reg, _info = load_model_streamed(
                    model_dir, env, device, quant="none", dtype=dt, verify=True)
                print(tr("model_loaded_dtype", dt=dt,
                          n=sum(p.numel() for p in model.parameters()) / 1e9))
                return model
            except Exception as e:  # noqa: BLE001
                last_error = e
                print(tr("model_load_fail_dtype", dt=dt, etype=type(e).__name__, e=e))
                model = None
        raise RuntimeError(tr("model_load_all_fail", last=last_error))
    last_error: Exception | None = None
    for dt in candidates:
        try:
            dtype = _base_dtype_for(dt)
        except AttributeError:
            raise RuntimeError(tr("dtype_unsupported", dt=dt))
        try:
            # マルチモーダル (vision_configを持つ) 場合はImageTextToTextを使う
            with open(model_dir / "config.json", encoding="utf-8") as f:
                cfg = json.load(f)
            is_vlm = "vision_config" in cfg or any("vision" in k.lower() for k in cfg.keys())
            if is_vlm:
                try:
                    from transformers import AutoModelForImageTextToText
                    model = AutoModelForImageTextToText.from_pretrained(
                        str(model_dir), dtype=dtype, trust_remote_code=trust_rc)
                except Exception:
                    model = AutoModelForCausalLM.from_pretrained(
                        str(model_dir), dtype=dtype, trust_remote_code=trust_rc)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    str(model_dir), dtype=dtype, trust_remote_code=trust_rc)

            model = model.to(device)
            model.eval()
            # 動作確認 (NaNなどが出るdtypeを弾く)
            tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trust_rc)
            if device.startswith("cuda"):
                # [v2.3.0] 断片化したVRAMを先に返す (スモークforwardでの
                # cuDNN workspace割当失敗 = "GET was unable..." 防止)
                torch.cuda.empty_cache()
            ids = tok("Hi", return_tensors="pt").to(device)
            out, cudnn_off = _cuda_smoke_forward(model, ids, device)
            if cudnn_off:
                print(tr("cudnn_off_notice"))
            if torch.isnan(out.logits.float()).any():
                raise RuntimeError(tr("model_nan_logits"))
            install_lm_head_contiguity_guard(model)
            print(tr("model_loaded_dtype", dt=dt,
                      n=sum(p.numel() for p in model.parameters()) / 1e9))
            return model
        except Exception as e:  # noqa: BLE001
            last_error = e
            print(tr("model_load_fail_dtype", dt=dt, etype=type(e).__name__, e=e))
            try:
                del model
            except Exception:
                pass
    raise RuntimeError(tr("model_load_all_fail", last=last_error))


def model_param_count(model: nn.Module) -> int:
    """モデルのパラメータ総数 (オフロード分も含む)。

    [v16] OffloadLinear / OffloadEmbedding は重みを nn.Parameter として
    登録しないため model.parameters() に現れない。tqa_param_count フック
    で加算する。
    """
    n = sum(p.numel() for p in model.parameters())
    for _path, m in model.named_modules():
        fn = getattr(m, "tqa_param_count", None)
        if callable(fn):
            n += int(fn())
    return n


def _model_class_for(model_dir: Path):
    """config.jsonの構造からモデルクラスを解決する (テキスト/VLM両対応)。"""
    import transformers

    with open(model_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    is_vlm = "vision_config" in cfg or any("vision" in k.lower() for k in cfg.keys())
    auto_cls = (transformers.AutoModelForImageTextToText if is_vlm
                else transformers.AutoModelForCausalLM)
    return auto_cls, cfg


def _keep_module_ids(model: nn.Module, registry, components: str = "both") -> set[int]:
    """量子化してはならないモジュール (摂動対象・lm_head) のid集合。

    [v6] registry.map の値は TargetModule (モジュールラッパ) なので
    「モジュール本体」のidを登録する (ラッパのidでは量子化回避が機能しない)。
    components="attn"/"mlp" のときは対象外コンポーネントの重みも
    量子化可能になる (融合専門家のINT4化を有効にする)。
    """
    keep: set[int] = set()
    if registry is not None:
        for comp in registry.components:
            if components == "attn" and comp != "attn_out":
                continue
            if components == "mlp" and comp != "mlp_down":
                continue
            for tms in registry.map[comp].values():
                for tm in tms:
                    keep.add(id(tm.module))
    top = model
    if hasattr(top, "get_base_model"):
        top = top.get_base_model()
    lm = getattr(top, "lm_head", None)
    if isinstance(lm, nn.Linear):
        keep.add(id(lm))
    return keep


def build_int4_eval_model(model: nn.Module, registry=None, device: str | None = None,
                         components: str = "both") -> nn.Module:
    """探索用にINT4重み量子化した評価モデルを「その場で」構築する (メモリ倍増なし)。

    摂動対象 (o_proj/down_proj) とlm_headは元精度のまま残すため、
    パッチ適用とlogits精度への影響がない。1モジュールずつ変換して
    元重みを即時解放するため、ピーク増加は1テンソル分で済む。
    """
    import gc
    from .quant4 import int4_coverage_bytes, swap_fused_experts_with_int4, swap_linears_with_int4
    keep = _keep_module_ids(model, registry, components=components)
    n_swap, n_bytes = swap_linears_with_int4(model, keep, device=device)
    # [v6] 融合3D専門家 (Qwen4Exp / Gemma4-MoE): 摂動対象でなければINT4化する
    n_swap_f, n_bytes_f = swap_fused_experts_with_int4(model, keep, device=device)
    gc.collect()  # 解放済みの元重みをアロケータに返却させる
    from .memguard import malloc_trim
    malloc_trim()
    print(tr("int4_build", n=(n_swap + n_swap_f),
             gb=(n_bytes + n_bytes_f) / (1024 ** 3)))
    _int4_coverage_report(model, registry, components=components)
    return model


def fused_target_bytes(model: nn.Module, registry, components: str = "both") -> float:
    """摂動対象としてbf16のまま残る融合専門家重みのバイト数。

    [v13] メタ骨組み (ストリーミング読み込み直後) でも機能する。
    metaテンソルは形状情報を持つため、numel×element_sizeで
    bf16換算のバイト数が求まる。
    """
    total = 0
    if registry is None:
        return 0.0
    seen: set[int] = set()
    for comp in registry.components:
        if components == "attn" and comp != "attn_out":
            continue
        if components == "mlp" and comp != "mlp_down":
            continue
        for tms in registry.map.get(comp, {}).values():
            for tm in tms:
                if tm.fused and id(tm.module) not in seen:
                    seen.add(id(tm.module))
                    # [v5] "up_proj" 追加: NemotronH系 (nemotron_h) の非ゲート
                    # 融合専門家 (gate_up_proj を持たず up_proj/down_proj のペア)。
                    for attr in ("gate_up_proj", "down_proj", "up_proj"):
                        t = getattr(tm.module, attr, None)
                        if torch.is_tensor(t):
                            total += t.numel() * t.element_size()
    return total


def _int4_coverage_report(model: nn.Module, registry, components: str = "both") -> None:
    """[v6] INT4適用率の報告とアーキテクチャ上の注記 (条件: 融合専門家)。"""
    try:
        from .quant4 import int4_coverage_bytes
        cov = int4_coverage_bytes(model)
        if cov["total_bytes"] > 0:
            print(tr("int4_coverage",
                     pct=100.0 * cov["int4_bytes"] / cov["total_bytes"],
                     gb=cov["int4_bytes"] / (1024 ** 3),
                     tot=cov["total_bytes"] / (1024 ** 3)))
        fused_gb = fused_target_bytes(model, registry, components=components) / (1024 ** 3)
        if fused_gb > 0.01:
            print(tr("int4_fused_note", gb=fused_gb))
    except Exception:
        pass


def _avail_gb_for(device: str) -> float:
    """[v13] 表示用: 現在の空きメモリ (GPU時は空きVRAM)。"""
    try:
        from .memguard import ram_available_gb, vram_free_gb
        if device.startswith("cuda"):
            vfree, _ = vram_free_gb(device)
            return vfree
        return ram_available_gb()
    except Exception:
        return 0.0


def _fused_keep_infeasible(model_dir: Path, device: str, fused_gb: float,
                           weights_budget_gb: float | None = None) -> bool:
    """[v13] 融合専門家ターゲットをbf16のまま保持するのが現実的か。

    保持した場合の必要メモリ ≒ (融合専門家以外をINT4化) + (融合専門家bf16)
    + マージン。ロード判断に使う予算 (CPU: 空きRAM×0.90 / GPU: 空きVRAM×0.82)
    を超えるなら、その実行はメモリ不足で完了しない。計測不能 (0) の場合は
    False を返し既存挙動を維持する。

    [v16] weights_budget_gb (オフロード実行の重み予算) が渡された場合、
    「重み予算の60%まで」で判定する (残り40%はINT4・対象Linear・埋め込みに
    必要なため。オフロードでは融合専門家はストリーミングできない)。
    """
    try:
        from .memguard import model_disk_gb, ram_available_gb, vram_free_gb
        disk = model_disk_gb(model_dir)
        est_keep = (max(0.0, disk - fused_gb)) * 0.30 + fused_gb + 0.95
        if weights_budget_gb is not None and device.startswith("cuda"):
            return est_keep > weights_budget_gb * 0.60
        if device.startswith("cuda"):
            vfree, _ = vram_free_gb(device)
            if vfree <= 0:
                return False
            return est_keep > vfree * 0.82
        avail = ram_available_gb()
        if avail <= 0:
            return False
        return est_keep > avail * 0.90
    except Exception:
        return False


def _embedding_int4_budget_gb(device: str, weights_budget_gb: float | None) -> float | None:
    """[v4.1] 巨大埋め込みのbf16保持可否判定に使う予算 (GB)。

    _fused_keep_infeasible と同一の基準 (CPU: 空きRAM×0.90 /
    GPU: 空きVRAM×0.82 / オフロード時: 重み予算×0.60)。
    計測不能の場合は None (既存挙動 = 量子化しない)。
    """
    try:
        from .memguard import ram_available_gb, vram_free_gb
        if weights_budget_gb is not None and device.startswith("cuda"):
            return weights_budget_gb * 0.60
        if device.startswith("cuda"):
            vfree, _ = vram_free_gb(device)
            return vfree * 0.82 if vfree > 0 else None
        avail = ram_available_gb()
        return avail * 0.90 if avail > 0 else None
    except Exception:
        return None


def plan_embedding_int4(model: nn.Module, model_dir: Path, device: str,
                        quant: str = "int4",
                        weights_budget_gb: float | None = None) -> dict[str, nn.Module]:
    """[v4.1] bf16のまま保持するとメモリに収まらない巨大埋め込みを選ぶ。

    Qwen4-35B-A3B (qwen4_moe) のPLE n-gram埋め込みは約20.5Bパラメータ
    (bf16で約41GB) あり、従来の「埋め込みは量子化しない」方針のままだと
    ストリーミングINT4ロードでもRAMに載らない。本関数は
    plan_load_strategy の est_int4 (disk×0.30 + margin) と同じ近似で
    「埋め込みをbf16のまま残した場合の投影メモリ」を計算し、予算を超える
    巨大埋め込み (EMB_INT4_MIN_BYTES以上) を大きい順にINT4化対象へ切り
    替える。メモリに余裕がある環境 (巨大埋め込みをbf16のまま載せられる)
    では何も選ばれないため、既存モデル・既存環境の挙動は一切変わらない。

    lm_head と重み共有 (tie) された埋め込みは出力精度のため対象外。

    戻り値: {named_modules準拠のパス: nn.Embeddingモジュール}
    """
    if quant != "int4":
        return {}
    try:
        from .quant4 import EMB_INT4_MIN_BYTES
    except Exception:
        return {}
    lm_weight = None
    top = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm = getattr(top, "lm_head", None)
    if lm is not None:
        lm_weight = getattr(lm, "weight", None)
    cands: list[tuple[str, nn.Module, int]] = []
    for path, mod in model.named_modules():
        if not isinstance(mod, nn.Embedding):
            continue
        w = getattr(mod, "weight", None)
        if not torch.is_tensor(w):
            continue
        if lm_weight is not None and w is lm_weight:
            continue   # lm_headとtie → 量子化しない
        nbytes = int(w.numel() * 2)   # bf16換算 (meta骨組みでも形状は使える)
        if nbytes >= EMB_INT4_MIN_BYTES:
            cands.append((path, mod, nbytes))
    if not cands:
        return {}
    budget = _embedding_int4_budget_gb(device, weights_budget_gb)
    if budget is None or budget <= 0:
        return {}
    try:
        from .memguard import model_disk_gb
        disk = model_disk_gb(model_dir)
    except Exception:
        disk = 0.0
    if disk <= 0:
        return {}
    gb = 1024 ** 3
    cands.sort(key=lambda c: -c[2])
    emb_all = sum(c[2] for c in cands) / gb
    kept = emb_all
    quantized = 0.0
    chosen: dict[str, nn.Module] = {}
    for path, mod, nbytes in cands:
        # 投影メモリ: (disk - 候補埋め込み) × 0.30 + INT4化分 + bf16保持分 + margin
        projected = (disk - emb_all) * 0.30 + quantized + kept + 0.95
        if projected <= budget:
            break
        chosen[path] = mod
        quantized += (nbytes / gb) * 0.28
        kept -= nbytes / gb
    return chosen


#: [v4.1] shard分割テンソルを「部分を全部保持してから連結」ではなく
#: 事前確保バッファへ書き込むようにする最小サイズ (bf16バイト)。
#: n-gram埋め込みのような巨大テーブルでは、従来の cat 方式は
#: 部分 (全体分) + 連結結果 (全体分) の2倍を一時持有するため、
#: 巨大埋め込みをbf16保持する大メモリ環境でもロードが破綻する。
_EMB_PREALLOC_MIN_BYTES = 1 * (1024 ** 3)


def load_model_streamed(model_dir: Path, env: EnvReport, device: str = "cpu",
                        quant: str = "int4", components: str = "both",
                        group_size: int = 128, dtype: str = "bfloat16",
                        load_device: str | None = None,
                        verify: bool = True,
                        weights_budget_gb: float | None = None,
                        offload_mgr=None,
                        ) -> tuple[nn.Module, Any, dict[str, Any]]:
    """メタデバイスで骨組みだけ構築し、テンソル単位でストリーミング読み込みする。

    bf16での一括読み込みがメモリに収まらないモデルを、SWAPなしで扱うための
    経路 (v2新設)。読み込みながら非対象LinearをINT4へ変換するため、
    ピークメモリは「対象レイヤのbf16 + 非対象のINT4 + 1チャンク分」に抑わる。

    [v7重要修正] 評価モデルの非量子化パラメータはdtype (既定bfloat16) へ
    鋳直す。v6までは from_config の既定 (fp32) のままだったため、
    ストリーミングINT4実行は実質fp32で動いていた (計算量・メモリ2倍。
    さらに脱量子化キャッシュの必要量も2倍になり、LRUスラッシングで
    毎forwardの再復号が発生していた)。

    [v16] オフロード実行 (Tiered offload):
      - load_device: テンソルを一時的に置くデバイス。オフロード実行では
        "cpu" を渡し、ロード後に OffloadManager.place が 3層
        (VRAM/DRAM/SSD) へ配置する。GPU直接ロードはCUDA OOMの危険が
        あるため行わない。
      - verify=False でロード後のスモークテスト (model.to(device) を
        含む) を省略できる (配置後にcliが計算デバイスでスモークテストする)。
      - weights_budget_gb: 融合専門家のbf16保持可否判定に使う重み予算
        (オフロード実行時)。Noneなら従来の空きVRAM基準。

    [v161] 即時配置 (Incremental tier placement):
      - offload_mgr を渡すと、読み込みと同時に3層配置が行われる。
        v1.6.0は「モデル全体をRAMへ積んでから place() で一括配置」
        だったため、DRAM 12GB・スワップなし (Colab T4) の環境では
        大規模MoE (ディスク67GB / INT4化後も約21GB) の読み込み途中に
        RAMが尽きて停止していた。v1.6.1では:
          * INT4モジュール: 構築直後に offload_mgr.place_int4_now()
            で VRAM予算 → DRAM予算 → SSD へ配置
          * その他の重み (摂動対象bf16・埋め込み・norm): 各シャードの
            読み込み完了ごとに offload_mgr.place_arrived() で配置
        このためRAMの保持量は高々1シャード分になり、モデル全体を
        RAMへ保持する期間はなくなる。

    戻り値: (model, ComponentRegistry, 情報dict)
    """
    from safetensors import safe_open
    from .arch import ComponentRegistry
    from .quant4 import (PackedInt4Linear, _params_on_meta, MIN_IN_FEATURES)

    from .envcheck import suppress_library_noise
    suppress_library_noise()   # import後にハンドラへノイズフィルタを接続

    tgt_device = load_device or device
    tgt_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}.get(dtype, torch.bfloat16)

    print(tr("stream_title"))
    if offload_mgr is not None:
        # [v161] 読み込みと同時に3層へ配置するモードであることを明示する
        print(tr("offload_incremental_note"))
    auto_cls, cfg_raw = _model_class_for(model_dir)
    from transformers import AutoConfig
    # [v11] auto_map (リモートコード) を持つモデルはtrust_remote_codeで読む
    trust_rc = _needs_remote_code(model_dir)
    remote_cls = None
    remote_err = None
    if trust_rc:
        print(tr("model_remote_code"))
        # [v11.1] transformers 4.x向けリモートコードを現在のtransformersで
        # 読めるようにする互換シム (5.xでの読み込み・forward失敗を修正)
        remote_cls, remote_err = _apply_remote_code_compat(model_dir)
    cfg = None
    if remote_cls is None and remote_err is not None:
        # [v5.0.1] リモートコード自体が現在の環境で読み込めない (mamba-ssm等の
        # 依存不足) 場合: transformers内蔵のネイティブ実装の設定で読み直す。
        # 例 nemotron_h系はリモートコードが mamba-ssm を必須要求するため
        # 非導入環境では必ずImportErrorになる。ネイティブ実装は mamba-ssm
        # 無しで動作 (PyTorch実装) し、同じconfig.jsonから設定を構築できる。
        native_cfg = _native_config_fallback(model_dir)
        if native_cfg is not None:
            print(tr("model_remote_broken", etype=type(remote_err).__name__,
                     e=remote_err))
            cfg = native_cfg
            trust_rc = False   # ネイティブ実装で構築する
            remote_cls = None
    if cfg is None:
        cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=trust_rc)

    # --- 1) 骨組みをメタパラメータで構築 (バッファは実テンソル) ---
    # [v4.0.0] default_dtype=tgt_dtype: from_pretrained(dtype=...) と同じ
    # 構築条件にする (既定dtypeパラメータ→評価dtype / 明示fp32パラメータ
    # (MoEルータ等) → fp32保持)。これによりfp32必須モジュールのforwardが
    # dtype不一致で落ちない (Inkling2Loop系の SoftmaxTopKRouter 等)。
    with _params_on_meta(default_dtype=tgt_dtype):
        try:
            model = auto_cls.from_config(cfg, trust_remote_code=trust_rc)
        except Exception:
            # [v11.1] from_config失敗時のフォールバック:
            # リモートコードモデルは解決済みクラスを直接構築する。
            # getattr(transformers, arch) はリモートコードでは必ず失敗し、
            # 本来のエラーをAttributeErrorで隠してしまうため使わない。
            if remote_cls is not None:
                model = remote_cls(cfg)
            else:
                import transformers
                arch = cfg_raw.get("architectures", [""])[0]
                model = getattr(transformers, arch)(cfg)
    model.eval()

    # --- 2) 構造レジストリ (量子化前に摂動対象を確定) ---
    registry = ComponentRegistry(model)
    keep = _keep_module_ids(model, registry, components=components)

    # [v13] メモリ自動調整: 融合3D専門家 (巨大MoEの大部分) が摂動対象で、
    # かつbf16のまま保持するとメモリに収まらない見込みの場合は、対象から
    # 外してINT4化する (attention/共有専門家のみで続行)。メモリが十分な
    # 場合は何もしない — 既存の both 動作は完全に維持される。
    n_fused_dropped = 0
    if quant == "int4" and components in ("both", "mlp"):
        fused_gb = fused_target_bytes(model, registry, components=components) / (1024 ** 3)
        if fused_gb > 0.01 and _fused_keep_infeasible(
                model_dir, device, fused_gb,
                weights_budget_gb=weights_budget_gb):
            drop_ids = set()
            for tms in registry.map.get("mlp_down", {}).values():
                for tm in tms:
                    if tm.fused:
                        drop_ids.add(id(tm.module))
            keep -= drop_ids
            mlp_map = registry.map.get("mlp_down", {})
            for li in list(mlp_map.keys()):
                kept_tms = [tm for tm in mlp_map[li] if id(tm.module) not in drop_ids]
                n_fused_dropped += len(mlp_map[li]) - len(kept_tms)
                if kept_tms:
                    mlp_map[li] = kept_tms
                else:
                    del mlp_map[li]
            if not mlp_map:
                registry.map.pop("mlp_down", None)
            print(tr("stream_fused_auto", gb=fused_gb, avail=_avail_gb_for(device),
                     n=n_fused_dropped))

    # --- 2b) [v4.1] 巨大埋め込み (PLE n-gram等) のINT4化計画 ---
    # Qwen4-35B-A3B (qwen4_moe) のn-gram埋め込みはbf16で約41GBあり、
    # 量子化しないとストリーミングINT4ロードでもRAMに載らない。
    # メモリに余裕がある環境では対象が空 (= 従来どおりbf16保持)。
    emb_int4_mods = plan_embedding_int4(model, model_dir, device, quant=quant,
                                        weights_budget_gb=weights_budget_gb)
    n_emb_int4 = 0

    # --- 3) シャードを1テンソルずつ読んで割り当て ---
    shard_files = sorted([f for f in os.listdir(model_dir) if f.endswith(".safetensors")])
    if not shard_files:
        raise RuntimeError(tr("no_safetensors", d=model_dir))

    from .quant4 import _set_tensor

    def _assign(key: str, t: torch.Tensor) -> None:
        """[v7] dtypeを鋳直して割り当てるラッパ (fp32骨組み問題の修正)。
        [v16] オフロード時は tgt_device (=cpu) へ置く。"""
        _set_tensor(model, key, t, tgt_device, tgt_dtype)

    def _place_int4_now(new_mod) -> None:
        """[v161] INT4モジュールを構築直後に3層 (VRAM→DRAM→SSD) へ配置する。

        RAMに積みっぱなしにせず、変換が済んだ時点で層へ移す。
        (v1.6.0はモデル全体をRAMへ保持してから配置していたため、
        Colab T4 (DRAM 12GB・スワップなし) で大規模MoEの読み込みが
        途中で停止していた)
        """
        if offload_mgr is not None and new_mod is not None:
            offload_mgr.place_int4_now(new_mod)

    n_swap = 0
    swapped_bytes = 0
    # [v6] 融合3D専門家のテンソルを集めるstash。チェックポイント上の書式は2種類:
    #   融合形式:  "...experts.down_proj" / "...experts.gate_up_proj" (3D)
    #   分割形式:  "...experts.{e}.down_proj.weight" + gate_proj/up_proj (2D毎)
    # 摂動対象なら 3D Parameterとして復元し、非対象なら (int4時) モジュールごと
    # PackedInt4FusedExperts へ置換する。
    import re as _re
    _expert_split_re = _re.compile(
        r"^(?P<base>.*)\.experts\.(?P<e>\d+)\."
        r"(?P<t>down_proj|gate_proj|up_proj|gate_up_proj|w1|w2|w3)(?:\.weight)?$")
    # [v11] w1/w2/w3 (Lfm2Moe等のチェックポイント書式) も分割形式として扱う
    # [v6] PLEのngram埋め込み等はチェックポイント上で "shard_N" 分割されている
    # (transformersのWeightConverter: Concatenate(dim=0))。数値順に連結して復元する。
    _shard_re = _re.compile(r"^(?P<base>.*)\.shard_(?P<idx>\d+)(?P<rest>\.weight)?$")
    shard_groups: dict[str, dict[int, torch.Tensor]] = {}

    def _walk(parts: list[str]) -> nn.Module | None:
        cur: nn.Module = model
        for p in parts:
            if p.isdigit():
                try:
                    cur = cur[int(p)]
                except (IndexError, TypeError):
                    return None
            else:
                nxt = getattr(cur, p, None)
                if nxt is None:
                    return None
                cur = nxt
        return cur

    # ------------------------------------------------ [v4.1] 埋め込みshard分割の事前レイアウト
    # 巨大埋め込みの shard_N 部分 (n-gram埋め込みはチェックポイント上で
    # 最大128分割) を「全部保持してから連結」すると、部分 (全体分) と
    # 連結結果 (全体分) の2倍を一時持有する。ここではシャードヘッダを
    # 事前スキャンして各部分の行オフセットを求め、事前確保バッファへ
    # 部分ごとに書き込む (INT4化対象はパック済みバッファへ直接パック)。
    _emb_prealloc: dict[str, dict] = {}   # モジュールパス -> plan

    def _emb_prealloc_plan_for(mod_path: str) -> dict | None:
        """対象モジュールパスの事前確保計画を作る (初回のみ)。"""
        if mod_path in _emb_prealloc:
            plan0 = _emb_prealloc[mod_path]
            return plan0 or None
        mod = _walk(mod_path.split("."))
        if not isinstance(mod, nn.Embedding):
            _emb_prealloc[mod_path] = {}   # 埋め込みでない: 以降の走査を省く
            return None
        w = mod.weight
        if not torch.is_tensor(w) or w.dim() != 2:
            _emb_prealloc[mod_path] = {}
            return None
        V, D = int(w.shape[0]), int(w.shape[1])
        bf16_bytes = V * D * 2
        is_int4 = any(mod is m for m in emb_int4_mods.values())
        if not is_int4 and bf16_bytes < _EMB_PREALLOC_MIN_BYTES:
            _emb_prealloc[mod_path] = {}   # 小さい: 従来のcat経路のまま
            return None
        from .quant4 import _pick_group
        pad = D % 2
        total = D + pad
        g = _pick_group(total, group_size)
        ng = total // g
        P = total // 2
        if is_int4:
            packed = torch.empty(V, P, dtype=torch.uint8)
            scale = torch.empty(V, ng, dtype=torch.float32)
            plan = {"kind": "int4", "mod_path": mod_path, "V": V, "D": D,
                    "g": g, "pad": pad, "packed": packed, "scale": scale,
                    "parts": {}, "done_parts": set(), "filled": 0, "total_rows": 0}
        else:
            buf = torch.empty(V, D, dtype=tgt_dtype)
            plan = {"kind": "bf16", "mod_path": mod_path, "V": V, "D": D,
                    "buf": buf, "parts": {}, "done_parts": set(),
                    "filled": 0, "total_rows": 0}
        _emb_prealloc[mod_path] = plan
        return plan

    if emb_int4_mods:
        emb_gb = sum(int(m.weight.numel()) * 2 for m in emb_int4_mods.values()) / (1024 ** 3)
        print(tr("emb_int4_auto", n=len(emb_int4_mods), gb=emb_gb,
                 avail=_avail_gb_for(device)))

    def _emb_scan_shard_headers() -> None:
        """シャードヘッダを事前スキャン (データは読まない): 各shard_N部分の
        行数を行オフセットへ確定させる。部分がどのシャードファイルに
        どんな順で現れても、正しい位置へ書き込めるようになる。
        """
        for _sf in shard_files:
            try:
                with safe_open(str(model_dir / _sf), framework="pt") as _fh:
                    for _rk in _fh.keys():
                        _mk = _shard_re.match(_resolve_key_alias(_rk))
                        if not _mk:
                            continue
                        _base = _mk.group("base")
                        _rest = _mk.group("rest") or ""
                        # base がモデル木上の埋め込みモジュールパスと一致するか
                        # (rest は ".weight" のみ対応。qwen4_moe等はこの書式)
                        if _rest not in (".weight", ""):
                            continue
                        plan = _emb_prealloc_plan_for(_base)
                        if plan is None:
                            continue
                        try:
                            shape = _fh.get_slice(_rk).get_shape()
                        except Exception:
                            continue
                        if len(shape) != 2:
                            continue
                        plan["parts"][int(_mk.group("idx"))] = int(shape[0])
            except Exception:
                pass
        # 行オフセットの確定 (idx昇順の累積。連結はdim=0のため)
        for plan in list(_emb_prealloc.values()):
            if not isinstance(plan, dict) or not plan:
                continue
            off = 0
            for idx in sorted(plan["parts"].keys()):
                nrows = plan["parts"][idx]
                plan["parts"][idx] = (off, nrows)
                off += nrows
            plan["total_rows"] = off

    def _emb_prealloc_feed(mod_path: str, idx: int, t: torch.Tensor) -> bool:
        """shard分割テンソルの1部分を事前確保バッファへ書き込む。消費時 True。"""
        plan = _emb_prealloc.get(mod_path)
        if not isinstance(plan, dict) or not plan or idx not in plan["parts"]:
            return False
        if idx in plan["done_parts"]:
            return True   # 重複キー: 破棄
        off, nrows = plan["parts"][idx]
        if t.dim() != 2 or int(t.shape[0]) != nrows:
            return False   # 想定外の形状: 従来経路へ
        if plan["kind"] == "int4":
            from .quant4 import pack_into_buffers
            pack_into_buffers(plan["packed"], plan["scale"], t, off, plan["g"])
        else:
            plan["buf"][off:off + nrows] = t.to(tgt_dtype)
        plan["done_parts"].add(idx)
        plan["filled"] += nrows
        return True

    def _build_packed_embedding(plan: dict) -> bool:
        """[v4.1] パック済みバッファから PackedInt4Embedding を構築して置換する。"""
        nonlocal n_swap, swapped_bytes, n_emb_int4
        from .quant4 import PackedInt4Embedding
        parts = plan["mod_path"].split(".")
        holder = _walk(parts[:-1])
        if holder is None:
            return False
        new_mod = PackedInt4Embedding.from_packed(
            plan["packed"], plan["scale"], plan["g"], plan["pad"],
            plan["V"], plan["D"], device=tgt_device, weight_dtype=tgt_dtype)
        setattr(holder, parts[-1], new_mod)
        n_swap += 1
        n_emb_int4 += 1
        swapped_bytes += new_mod.memory_bytes()
        _place_int4_now(new_mod)
        plan["packed"] = None
        plan["scale"] = None
        return True

    def _int4_embedding_from_shard_slice(fh, key: str, group_size_: int):
        """[v4.1] 埋め込みテンソル (V, D) を行チャンクで読みながらINT4パックする。

        単一キーで保存された巨大埋め込み (shard分割されていない形式) 用。
        (_int4_from_shard_slice の埋め込み版)
        """
        from .quant4 import (_pick_group, pack_into_buffers, _PACK_CHUNK_ELEMS)
        sl = fh.get_slice(key)
        shape = sl.get_shape()
        V, D = int(shape[0]), int(shape[1])
        pad = D % 2
        total = D + pad
        g = _pick_group(total, group_size_)
        ng = total // g
        P = total // 2
        packed = torch.empty(V, P, dtype=torch.uint8)
        scale = torch.empty(V, ng, dtype=torch.float32)
        rows = max(1, _PACK_CHUNK_ELEMS // max(1, D))
        for r0 in range(0, V, rows):
            r1 = min(V, r0 + rows)
            t = sl[r0:r1]
            pack_into_buffers(packed, scale, t, r0, g)
            del t
        return packed, scale, g, pad, V, D

    pending: dict[int, dict] = {}

    def _nongated_experts_container(container) -> bool:
        """[v5] 非ゲート融合専門家コンテナ (NemotronHExperts / nemotron_h系) か。

        gate_up_proj (ゲート連結型) も gate_proj (ゲート分割型) も持たず
        up_proj / down_proj の3Dペアだけを格納するコンテナ。チェックポイント
        の分割形式は「up_proj単独」でup側が完結する (save_pretrainedの出力書式)。
        """
        try:
            up = getattr(container, "up_proj", None)
            return (torch.is_tensor(up) and up.dim() == 3
                    and not torch.is_tensor(getattr(container, "gate_up_proj", None))
                    and not torch.is_tensor(getattr(container, "gate_proj", None)))
        except Exception:
            return False

    def _split_experts_complete(stash: dict, E: int) -> bool:
        """[v13] 分割形式の専門家stashが全専門家分揃ったか (即時flushの判定)。

        _flush_pending_experts の have_down/have_gu と同一基準。
        """
        tensors = stash.get("tensors", {})
        if len(tensors) < E:
            return False
        t0 = tensors.get(0, {})
        dn_name = "down_proj" if "down_proj" in t0 else "w2"
        # [v5] 非ゲート専門家 (NemotronH系): up側は up_proj 単独で完結
        if _nongated_experts_container(stash.get("container")):
            for e in range(E):
                td = tensors.get(e)
                if not td or dn_name not in td or "up_proj" not in td:
                    return False
            return True
        for e in range(E):
            td = tensors.get(e)
            if not td or dn_name not in td:
                return False
            if "gate_up_proj" in td:
                continue
            if dn_name == "down_proj":
                if not ("gate_proj" in td and "up_proj" in td):
                    return False
            else:
                if not ("w1" in td and "w3" in td):
                    return False
        return True

    def _note_split_expert(key: str, t: torch.Tensor) -> bool:
        """分割形式の専門家テンソル1つを処理する。消費した場合 True。

        対象が「融合3D専門家」(num_experts属性を持つコンテナ) ならstashへ貯め、
        古典的な ModuleList per-expert Linear なら False を返して通常経路へ。
        [v13] 1コンテナ分揃った時点で即座に復元/INT4化する。従来は全
        シャード読み終わるまでbf16のまま保持し続けたため、巨大MoEで
        ピークメモリがモデル全体サイズに達していた。
        """
        m = _expert_split_re.match(key)
        if not m:
            return False
        base_parts = m.group("base").split(".")
        holder = _walk(base_parts)
        if holder is None and _conv_renamings:
            # [v5] チェックポイント名がモデル木の名前と異なる場合
            # (nemotron_h系: backbone.* → model.* リネーム) は、リネーム後の
            # 基部でもう一度走査する。これがないと変換グループ経路に落ち、
            # パターン単位のstashが専門家ごとのテンソルを上書きして
            # 「最後の1専門家だけ」の3Dテンソル (E=1) を作る (v4.1.0と同一
            # の不具合: forwardが "matrix batch sizes have to match" で失敗)。
            try:
                renamed_base, _r_matched = _renamed_and_conv(m.group("base"))
                if renamed_base and renamed_base != m.group("base"):
                    holder = _walk(renamed_base.split("."))
                    if holder is not None:
                        # 復元 (flush) はリネーム後の基部で行う
                        base_parts = renamed_base.split(".")
            except Exception:
                holder = None
        container = getattr(holder, "experts", None) if holder is not None else None
        if (container is None or not isinstance(container, nn.Module)
                or not getattr(container, "num_experts", None)):
            return False   # 古典的MoE (ModuleList) → 通常割当て
        e = int(m.group("e"))
        tname = m.group("t")
        stash = pending.get(id(container))
        if stash is not None and "container" not in stash:
            return False   # [v13] 融合形式のpacked stashと衝突 → 生割当てへ
        stash = pending.setdefault(id(container), {
            "container": container, "holder": holder, "name": "experts",
            "tensors": {}, "orig_keys": {}})
        stash["tensors"].setdefault(e, {})[tname] = t
        stash["orig_keys"].setdefault(e, {})[tname] = key
        E = int(container.num_experts)
        if _split_experts_complete(stash, E):
            _flush_pending_experts(only=id(container))
        return True

    def _stack_split(tensors: dict, tname: str, e_max: int):
        return torch.stack([tensors[e][tname] for e in range(e_max)])

    def _flush_pending_experts(only: int | None = None) -> None:
        """stash済み分割形式専門家を復元 (3D Parameter) またはINT4置換する。

        [v13] only 指定時はそのコンテナのみ処理する (読み込み中の即時
        flush用)。融合形式の packed stash はここでは扱わない。
        [v13] n_swap/swapped_bytes の加算には nonlocal が必要 (v6以来の潜在
        バグ: 非keepの分割専門家をINT4化する経路が実行されると
        UnboundLocalError でクラッシュしていた。テストが常にkeep (摂動対象)
        経路だったため発見されていなかった)。
        """
        nonlocal n_swap, swapped_bytes
        for stash in list(pending.values()):
            if "container" not in stash:
                continue   # [v13] 融合形式のpacked stash → 末尾の残り処理で対応
            if only is not None and id(stash["container"]) != only:
                continue
            container = stash["container"]
            holder = stash["holder"]
            tensors = stash["tensors"]
            E = int(container.num_experts)
            try:
                # [v11] 専門家2Dの属性名は down_proj または w2 (Lfm2Moe等)
                t0 = tensors.get(0, {})
                dn_name = "down_proj" if "down_proj" in t0 else "w2"
                have_down = all(e in tensors and dn_name in tensors[e]
                                for e in range(E))
                # [v5] 非ゲート専門家 (NemotronH系): up側は up_proj 単独で完結
                nongated = _nongated_experts_container(container)
                if nongated:
                    have_gu = all(e in tensors and "up_proj" in tensors[e]
                                  for e in range(E))
                else:
                    have_gu = all(
                        e in tensors and (("gate_proj" in tensors[e] and "up_proj" in tensors[e])
                                          or "gate_up_proj" in tensors[e]
                                          or ("w1" in tensors[e] and "w3" in tensors[e]))
                        for e in range(E))
                if not (have_down and have_gu):
                    raise RuntimeError("incomplete split-expert tensors")
                dn = _stack_split(tensors, dn_name, E)
                if nongated:
                    # [v5] up側の3D属性は up_proj (gate_up_proj ではない)
                    gu = _stack_split(tensors, "up_proj", E)
                elif "gate_up_proj" in tensors[0]:
                    gu = _stack_split(tensors, "gate_up_proj", E)
                elif "gate_proj" in tensors[0]:
                    gu = torch.stack([
                        torch.cat([tensors[e]["gate_proj"], tensors[e]["up_proj"]], dim=0)
                        for e in range(E)])
                else:
                    # [v11] w1 (gate) / w3 (up) の並びで gate_up へ連結する
                    gu = torch.stack([
                        torch.cat([tensors[e]["w1"], tensors[e]["w3"]], dim=0)
                        for e in range(E)])
                if quant == "int4" and id(container) not in keep:
                    from .quant4 import PackedInt4FusedExperts
                    new_mod = PackedInt4FusedExperts(gu, dn, container.act_fn,
                                                     device=tgt_device,
                                                     gated=not nongated)
                    setattr(holder, stash["name"], new_mod)
                    n_swap += 1
                    swapped_bytes += new_mod.memory_bytes()
                    _place_int4_now(new_mod)
                else:
                    # [v5] 非ゲートの復元先属性は up_proj (NemotronHExperts)
                    up_attr = "up_proj" if nongated else "gate_up_proj"
                    pdt = None
                    for attr, val in (("down_proj", dn), (up_attr, gu)):
                        cur = getattr(container, attr, None)
                        dt = cur.dtype if torch.is_tensor(cur) else None
                        pdt = pdt or dt
                        # [v7] meta骨組みはfp32既定のため、評価dtype (通常bf16) を優先
                        setattr(container, attr, torch.nn.Parameter(
                            val.to(device=tgt_device, dtype=(tgt_dtype if pdt == torch.float32 else (dt or tgt_dtype))),
                            requires_grad=False))
            except Exception:
                # 復元失敗: 生テンソルを従来の_set_tensorで割当て
                for e, td in tensors.items():
                    for tname, tv in td.items():
                        try:
                            _assign(stash["orig_keys"][e][tname], tv)
                        except Exception:
                            pass
            pending.pop(id(container), None)

    def _pack_3d_shard_slice(fh, key: str, group_size: int = 128):
        """[v13] 融合3D専門家テンソル [E, out, in] を専門家ブロック単位に
        チャンク読みしながらINT4パックする (2D Linear経路と同じ低ピーク)。

        戻り値: (packed[E*out, P], scale[E*out, ng], g, pad, out_f, in_f, E)
        """
        from .quant4 import (_pick_group, pack_into_buffers, _PACK_CHUNK_ELEMS)
        sl = fh.get_slice(key)
        shape = sl.get_shape()
        E, out_f, in_f = int(shape[0]), int(shape[1]), int(shape[2])
        pad = in_f % 2
        total = in_f + pad
        g = _pick_group(total, group_size)
        ng = total // g
        P = total // 2
        packed = torch.empty(E * out_f, P, dtype=torch.uint8)
        scale = torch.empty(E * out_f, ng, dtype=torch.float32)
        rows_per_chunk = max(1, _PACK_CHUNK_ELEMS // max(1, out_f * in_f))
        for e0 in range(0, E, rows_per_chunk):
            e1 = min(E, e0 + rows_per_chunk)
            t = sl[e0:e1].reshape(-1, in_f)
            pack_into_buffers(packed, scale, t, e0 * out_f, g)
            del t
        return packed, scale, g, pad, out_f, in_f, E

    def _fused_packed_fallback(stash: dict) -> None:
        """[v13] packed stashからの復元: 脱量子化して生割当てに戻す。"""
        from .quant4 import dequant_int4
        for w, (p, s, g, pad) in stash.get("packed", {}).items():
            try:
                out_f, in_f = stash["dims"][w]
                w3d = dequant_int4(p, s, g, out_f, in_f, tgt_dtype, pad)
                _assign(stash["orig_keys"][w], w3d.reshape(-1, out_f, in_f))
            except Exception:
                pass

    def _flush_fused_packed(mod, holder, stash: dict, name: str) -> bool:
        """[v4.0.0] gate_up/down両方のパック済みstashから PackedInt4FusedExperts
        を構築して置換する (シャード直接読みと変換済みテンソル経路の共用)。
        """
        nonlocal n_swap, swapped_bytes
        try:
            from .quant4 import PackedInt4FusedExperts
            # [v5] up側テンソル名: ゲート融合型 (Qwen4Exp等) は gate_up_proj、
            # 非ゲート型 (NemotronH系) は up_proj。
            gu_key = ("gate_up_proj" if "gate_up_proj" in stash["packed"]
                      else "up_proj")
            gated = (gu_key == "gate_up_proj")
            gp, gs, gg, gpad = stash["packed"][gu_key]
            dp, ds, dg, dpad = stash["packed"]["down_proj"]
            gu_out, gu_in = stash["dims"][gu_key]
            dn_out, dn_in = stash["dims"]["down_proj"]
            new_mod = PackedInt4FusedExperts.from_packed(
                gp, gs, gg, gpad, gu_out, gu_in,
                dp, ds, dg, dpad, dn_out, dn_in,
                mod.num_experts, mod.act_fn, device=tgt_device, gated=gated)
            setattr(holder, name, new_mod)
            n_swap += 1
            swapped_bytes += new_mod.memory_bytes()
            _place_int4_now(new_mod)
            pending.pop(id(mod), None)
            return True
        except Exception:
            # 構築失敗: 脱量子化して生割当て (meta残しを防ぐ)
            pending.pop(id(mod), None)
            _fused_packed_fallback(stash)
            return False

    def _try_fused_experts_packed(fh, key: str, walk_key: str | None = None) -> bool:
        """[v13] 融合3D形式の専門家テンソルをシャードから直接INT4パックする。

        従来は1つ目のテンソル (gate_up_proj: レイヤの専門家重みの半分) を
        bf16のまま保持して相手の到着を待っていた。この間の保持量は小さくない
        (Qwen3.5-35B-A3Bでは全レイヤ分で数十GBに達するレイアウトもあり得る)
        ため、読んだ時点で即座にパックして縮小する。摂動対象 (keep) と
        INT4以外のロードは従来どおり生割当て (bf16) に戻す。

        [v4.0.0] walk_key: モデル木側の名前 (鍵名変換ブリッジ適用後)。
        key はシャード上の読み取りに使う元の名前。
        """
        nonlocal n_swap, swapped_bytes
        parts = (walk_key or key).split(".")
        if quant != "int4" or len(parts) < 3:
            return False
        # [v5] "up_proj" 追加: NemotronH系の非ゲート融合専門家
        # (gate_up_proj の代わりに up_proj の3Dベア)。
        if parts[-1] not in ("gate_up_proj", "down_proj", "up_proj"):
            return False
        holder = _walk(parts[:-2])
        mod = getattr(holder, parts[-2], None) if holder is not None else None
        if (holder is None or mod is None
                or not getattr(mod, "num_experts", None) or id(mod) in keep):
            return False
        which = parts[-1]
        stash = pending.get(id(mod))
        if stash is not None and stash.get("kind") != "fused_packed":
            return False   # 他の経路のstashと衝突 → 生割当てに戻す
        if stash is None:
            stash = pending.setdefault(id(mod), {
                "kind": "fused_packed", "mod": mod, "holder": holder,
                "packed": {}, "dims": {}, "orig_keys": {}})
        if which in stash["packed"]:
            return True   # 重複キー: 既にパック済みなので破棄
        p, s, g, pad, out_f, in_f, _E = _pack_3d_shard_slice(fh, key, group_size)
        stash["packed"][which] = (p, s, g, pad)
        stash["dims"][which] = (out_f, in_f)
        stash["orig_keys"][which] = key
        if len(stash["packed"]) < 2:
            return True   # 1つ目: パック済みで保持 (bf16の1/4以下のサイズ)
        return _flush_fused_packed(mod, holder, stash, parts[-2])

    def _int4_from_shard_slice(fh, key: str, mod: nn.Linear, group_size: int = 128,
                               tgt_dtype: torch.dtype = torch.bfloat16):
        """[v7] safetensorsスライスを行チャンクで読みながらINT4パックする。

        従来 (v6) は fh.get_tensor(key) でテンソル全体を読んだうえで
        パック中間体 (数倍サイズ) を生成していたため、RSS高水位が
        「INT4なのにbf16より多い」状態を残していた。この経路は
        1チャンク (~16MB) 分しか一時メモリを持たない。
        """
        from .quant4 import (PackedInt4Linear, _pick_group, pack_into_buffers,
                             _PACK_CHUNK_ELEMS)
        sl = fh.get_slice(key)
        shape = sl.get_shape()
        out_f, in_f = int(shape[0]), int(shape[1])
        pad = in_f % 2
        total = in_f + pad
        g = _pick_group(total, group_size)
        ng = total // g
        P = total // 2
        packed = torch.empty(out_f, P, dtype=torch.uint8)
        scale = torch.empty(out_f, ng, dtype=torch.float32)
        rows = max(1, _PACK_CHUNK_ELEMS // max(1, in_f))
        for r0 in range(0, out_f, rows):
            r1 = min(out_f, r0 + rows)
            t = sl[r0:r1]
            pack_into_buffers(packed, scale, t, r0, g)
            del t
        # [v11.1] 互換用 .weight メタテンソルのdtypeには「評価dtype (tgt_dtype)」
        # を使う。ストリーミング読み込みでは非量子化パラメータ (埋め込み・層ノルム・
        # 摂動対象) がすべてtgt_dtypeへ鋳直されるため、リモートコードの forward が
        # ``hidden_states.to(module.weight.dtype)`` で鋳直す先もtgt_dtypeで
        # ある必要がある (チェックポイントのdtypeを使うとdtype混在で衝突する)。
        return PackedInt4Linear.from_packed(packed, scale, g, pad, in_f,
                                            out_features=out_f, device=tgt_device,
                                            weight_dtype=tgt_dtype)

    def _drop_file_cache(fname: str) -> None:
        """[v7] 読み終えたシャードのページキャッシュをOSへ返す (Linux)。

        ストリーミング読み込みはテンソルをコピーして保持するため、
        mmap 由来のファイルページは読み込み後不要である。放置すると
        低メモリ環境でRSSを押し上げる (実測で約0.9GB)。カーネルは圧力が
        かかるまで返さないため、posix_fadvise(DONTNEED)で明示的に返す。
        """
        try:
            fd = os.open(str(model_dir / fname), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (AttributeError, OSError):
            pass

    # [v13] シャード毎のgc/ヒープ返却で使う (Linux以外ではno-op)
    from .memguard import malloc_trim

    # [v4.0.0] チェックポイント鍵名変換 (transformers conversion mapping) の
    # ブリッジ。Inkling2Loop系 (Inkling-2-Mini) のように「チェックポイント上
    # の鍵名 (attn.wo_ud 等) がモデル木の名前 (self_attn.o_proj.linear 等) と
    # 異なる」チェックポイントでもストリーミングINT4ロードが動くようにする。
    # 変換を持たないモデルでは変換リストが空のため挙動は一切変わらない。
    _conv_renamings: list = []
    _conv_converters: list = []
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        _convs = get_model_conversion_mapping(model, add_legacy=False) or []
        from transformers.core_model_loading import (WeightRenaming,
                                                     WeightConverter)
        _conv_renamings = [c for c in _convs if isinstance(c, WeightRenaming)]
        _conv_converters = [c for c in _convs if isinstance(c, WeightConverter)]
    except Exception:
        _conv_renamings, _conv_converters = [], []

    def _renamed_and_conv(key: str) -> tuple[str, str | None]:
        """チェックポイント鍵にリネーム列を適用し、変換器のマッチを調べる。

        戻り値: (リネーム後の鍵, マッチした変換器のsourceパターン or None)。
        実物のfrom_pretrainedと同じ順 (リネーム→変換器) で当てる —
        変換器のスコーププレフィックス (language_model等) はリネーム後の
        鍵名を前提とするため。
        """
        try:
            from transformers.core_model_loading import (apply_converters,
                                                         apply_renamings)
            renamed = (apply_renamings(key, _conv_renamings)
                       if _conv_renamings else key)
            matched = None
            if _conv_converters:
                _, matched = apply_converters(renamed, _conv_converters)
            return renamed, matched
        except Exception:
            return key, None

    # [v5.0.1] ルート接頭辞の異なるチェックポイント対応。nemotron_h系のNeMo形式
    # チェックポイントはルートが ``backbone.*`` (backbone.embeddings.weight /
    # backbone.layers.N.mixer.*) だが、transformers内蔵のネイティブ実装のモデル木は
    # ルートが ``model.*`` になる (リモートコード読み込みならリモート実装側が
    # backbone.* を持つため鍵名が一致する。ネイティブフォールバック読み込みで
    # 初めてこの差が現れる)。nemotron_hはtransformersの変換マッピング
    # (backbone→model の WeightRenaming) を持たないため、自前で差し替える。
    #
    # 安全性: 第1セグメントがモデル木のルートに「存在する」鍵は一切変更しない
    # (= 既存アーキテクチャの挙動は完全に不変)。存在しない場合だけ、第2セグ
    # メント直下を持つ別ルートへ差し替える (元の鍵は anyway 未割当てで落ちる)。
    _root_children: dict[str, nn.Module] = dict(model.named_children())
    _root_alias_memo: dict[str, str] = {}

    def _root_prefix_alias(key: str) -> str:
        """チェックポイント鍵のルート接頭辞をモデル木に存在する根へ差し替える。"""
        if key in _root_alias_memo:
            return _root_alias_memo[key]
        out = key
        try:
            seg = key.split(".")
            if len(seg) >= 2 and seg[0] not in _root_children:
                for _rn, _rc in _root_children.items():
                    if hasattr(_rc, seg[1]):
                        out = _rn + key[len(seg[0]):]
                        break
        except Exception:
            out = key
        _root_alias_memo[key] = out
        return out

    def _resolve_key_alias(key: str) -> str:
        """チェックポイント鍵を変換マッピングでモデル側の名前へ替える。

        WeightRenaming のみ適用する (単純リネーム)。WeightConverter に触れた
        鍵 (多鍵変換: InklingのNVFP4専門家グループ等) はここでは変換しない
        (リネームが量子化テンソルを誤った経路へ流すことを防ぐため、変換器の
        source pattern に触れた鍵は _try_conversion_group へ回す)。
        [v5.0.1] 変換マッピングで解決しなかった鍵は、ルート接頭辞差し替え
        (backbone.* → model.*) のフォールバックを試す。
        """
        if not _conv_renamings and not _conv_converters:
            return _root_prefix_alias(key)
        try:
            renamed, matched = _renamed_and_conv(key)
            if matched is not None:
                return key   # 変換器グループの鍵: 生のまま渡す
            if renamed == key:
                return _root_prefix_alias(key)
            # 変換後の名前がモデル木に存在するか (meta骨組み上で確認)
            try:
                model.get_parameter(renamed)
                return renamed
            except Exception:
                return key
        except Exception:
            return key

    _conv_stash: dict[str, dict] = {}

    def _pack_3d_tensor(t: torch.Tensor):
        """[v4.0.0] メモリ上の融合3D専門家テンソル (E, out, in) をINT4パックする。
        (_pack_3d_shard_slice のシャード読み版のテンソル直渡し版)"""
        from .quant4 import (_pick_group, pack_into_buffers, _PACK_CHUNK_ELEMS)
        E, out_f, in_f = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
        pad = in_f % 2
        total = in_f + pad
        g = _pick_group(total, group_size)
        ng = total // g
        P = total // 2
        packed = torch.empty(E * out_f, P, dtype=torch.uint8)
        scale = torch.empty(E * out_f, ng, dtype=torch.float32)
        rows_per_chunk = max(1, _PACK_CHUNK_ELEMS // max(1, out_f * in_f))
        for e0 in range(0, E, rows_per_chunk):
            e1 = min(E, e0 + rows_per_chunk)
            tb = t[e0:e1].reshape(-1, in_f)
            pack_into_buffers(packed, scale, tb, e0 * out_f, g)
        return packed, scale, g, pad

    def _try_conversion_group(key: str, t: torch.Tensor) -> bool:
        """[v4.0.0] WeightConverter の多鍵グループ (InklingのNVFP4専門家等) を
        処理する。構成テンソルが揃った時点で変換 (脱量子化) を実行し、結果の
        モデル側テンソルを既存の融合専門家経路 (INT4パック / 生割当て) へ流す。
        """
        if not _conv_converters:
            return False
        try:
            from transformers.core_model_loading import apply_converters
        except Exception:
            return False
        renamed_key, _ = _renamed_and_conv(key)
        for conv in _conv_converters:
            try:
                renamed, matched_pattern = apply_converters(renamed_key, [conv])
            except Exception:
                continue
            if matched_pattern is None:
                continue
            slot = _conv_stash.setdefault(renamed, {"conv": conv, "tensors": {}})
            slot["tensors"][matched_pattern] = t
            needed = list(getattr(conv, "source_patterns", []))
            if not all(p in slot["tensors"] for p in needed):
                return True   # まだ揃っていない: 保持 (量子化スケール等の小テンソル)
            _conv_stash.pop(renamed, None)
            try:
                # WeightConverter.convert と同一の操作列を手動適用する
                collected = {p: [slot["tensors"][p]] for p in needed}
                for op in getattr(conv, "operations", []):
                    collected = op.convert(
                        collected,
                        source_patterns=list(conv.source_patterns),
                        target_patterns=list(conv.target_patterns),
                        full_layer_name=renamed, model=model)
                tensors = [v[0] if isinstance(v, list) else v
                           for v in collected.values()]
                tensor = tensors[0] if tensors else None
            except Exception:
                return False
            if tensor is not None:
                _handle_converted_tensor(renamed, tensor)
            return True
        return False

    def _handle_converted_tensor(full_name: str, tensor: torch.Tensor) -> None:
        """変換済み (モデル側の名前の) テンソルを通常経路へ投入する。

        融合3D専門家 (gate_up_proj / down_proj) はINT4パック経路へ、それ以外は
        生割当て (評価dtypeへ鋳直し) へ流す。
        """
        leaf = full_name.split(".")[-1]
        # [v5] "up_proj" 追加: NemotronH系の非ゲート融合専門家 (up_proj/
        # down_proj の3Dペア)。gated判定は _flush_fused_packed 側で行う。
        if tensor.dim() == 3 and quant == "int4" \
                and leaf in ("gate_up_proj", "down_proj", "up_proj"):
            parts = full_name.split(".")
            holder = _walk(parts[:-2])
            mod = getattr(holder, parts[-2], None) if holder is not None else None
            if (holder is not None and mod is not None
                    and getattr(mod, "num_experts", None) and id(mod) not in keep):
                try:
                    p, s, g, pad = _pack_3d_tensor(tensor)
                    dims = (int(tensor.shape[1]), int(tensor.shape[2]))
                    stash = pending.get(id(mod))
                    if stash is None or stash.get("kind") != "fused_packed":
                        stash = pending.setdefault(id(mod), {
                            "kind": "fused_packed", "mod": mod, "holder": holder,
                            "packed": {}, "dims": {}, "orig_keys": {}})
                    stash["packed"][leaf] = (p, s, g, pad)
                    stash["dims"][leaf] = dims
                    stash["orig_keys"][leaf] = full_name
                    if len(stash["packed"]) >= 2:
                        _flush_fused_packed(mod, holder, stash, parts[-2])
                    return
                except Exception:
                    pass
        try:
            _assign(full_name, tensor)
        except Exception:
            pass

    # [v4.1] 埋め込みshard分割の事前レイアウト確定 (ヘッダのみ読み取り。
    # 対象が無ければ何も起こらない - 小さいshard分割テンソルは従来の
    # cat経路のまま)
    _emb_scan_shard_headers()

    for sf in shard_files:
        with safe_open(str(model_dir / sf), framework="pt") as fh:
            keys = list(fh.keys())
            for raw_key in keys:
                key = _resolve_key_alias(raw_key)
                parts = key.split(".")
                leaf = parts[-1]
                swapped = False
                if leaf == "weight" and len(parts) >= 2 and quant == "int4":
                    holder = _walk(parts[:-2])
                    mod = getattr(holder, parts[-2], None) if holder is not None else None
                    if (isinstance(mod, nn.Linear) and id(mod) not in keep
                            and mod.in_features >= MIN_IN_FEATURES):
                        try:
                            new_mod = _int4_from_shard_slice(fh, raw_key, mod, group_size,
                                                             tgt_dtype)
                            setattr(holder, parts[-2], new_mod)
                            n_swap += 1
                            swapped_bytes += new_mod.memory_bytes()
                            swapped = True
                            _place_int4_now(new_mod)
                        except Exception:
                            pass  # 変換失敗時は通常割当てへ
                    elif (isinstance(mod, nn.Embedding)
                          and any(mod is m for m in emb_int4_mods.values())):
                        # [v4.1] 単一キーで保存された巨大埋め込み (shard分割
                        # されていない形式): 行チャンクで読みながらINT4パック
                        try:
                            p, s, g, pad, V, D = _int4_embedding_from_shard_slice(
                                fh, raw_key, group_size)
                            from .quant4 import PackedInt4Embedding
                            new_mod = PackedInt4Embedding.from_packed(
                                p, s, g, pad, V, D, device=tgt_device,
                                weight_dtype=tgt_dtype)
                            setattr(holder, parts[-2], new_mod)
                            n_swap += 1
                            n_emb_int4 += 1
                            swapped_bytes += new_mod.memory_bytes()
                            swapped = True
                            _place_int4_now(new_mod)
                        except Exception:
                            pass  # 変換失敗時は通常割当てへ
                if not swapped and quant == "int4" \
                        and leaf in ("gate_up_proj", "down_proj", "up_proj"):
                    # [v13] 融合3D専門家: bf16実体を作る前にシャードから直接
                    # INT4パックする (bf16の保持待ち合わせを廃止)
                    # [v4.0.0] 読み取りは素の鍵名・木探索は変換後名で行う
                    # [v5] up_proj (NemotronH系の非ゲート専門家) も同じ経路で扱う
                    try:
                        if _try_fused_experts_packed(fh, raw_key, walk_key=key):
                            swapped = True
                    except Exception:
                        pass  # 失敗時は通常割当てへ
                if not swapped:
                    t = fh.get_tensor(raw_key)
                    m_shard = _shard_re.match(key)
                    if m_shard:
                        # [v4.1] 巨大埋め込みのshard分割部分: 事前確保バッファへ
                        # (INT4化対象はパック済みバッファへ直接パック。
                        #  対象外は従来どおりshard_groupsへ貯めて後で連結)
                        if _emb_prealloc_feed(m_shard.group("base"),
                                              int(m_shard.group("idx")), t):
                            swapped = True
                            del t
                        else:
                            _pl = _emb_prealloc.get(m_shard.group("base"))
                            if isinstance(_pl, dict) and _pl and _pl.get("filled", 0) > 0:
                                # 一部Already書き込み済みの計画と衝突: ここで
                                # 分割すると連結結果が欠損する (無音破損) ので
                                # ストリーミングを中断して標準ロードへ投げる
                                del t
                                raise RuntimeError(
                                    tr("emb_prealloc_conflict", key=key))
                            base_key = m_shard.group("base") + (m_shard.group("rest") or "")
                            shard_groups.setdefault(base_key, {})[int(m_shard.group("idx"))] = t
                            swapped = True
                if not swapped and quant == "int4":
                    # 分割形式の専門家テンソル (摂動対象でもstashして3D復元。
                    #   [v13] 1コンテナ分揃った時点で即時flush)
                    # [v4.1] 多鍵変換グループよりも先に判定する。
                    # qwen4_moe (Qwen4-35B-A3B) を save_pretrained で保存すると
                    # 専門家は「experts.{e}.gate_proj/up_proj/down_proj.weight」
                    # の分割形式になるが、transformersはこれらの鍵に対して
                    # WeightConverter (gate_proj+up_proj → gate_up_proj) を持つ。
                    # 従来の順序では変換グループが先に鍵を消費し、パターン単位
                    # のstashが専門家ごとのテンソルを上書きして「最後の1専門家
                    # だけ」の3Dテンソル (E=1) を作っていた (forwardが
                    # "matrix batch sizes have to match"で失敗)。
                    # _note_split_expert はコンテナのnum_expertsで完了判定する
                    # 正しい経路のため、こちらを優先する (InklingのNVFP4鍵
                    # (w13_weight等) は正規表現にマッチしないため影響なし)。
                    if _note_split_expert(key, t):
                        swapped = True
                elif not swapped and not (leaf == "weight" and quant == "int4"):
                    # int4以外でも分割形式専門家は3D復元が必要
                    if _note_split_expert(key, t):
                        swapped = True
                if not swapped and _conv_converters and key == raw_key:
                    # [v4.0.0] 多鍵変換グループ (InklingのNVFP4専門家等):
                    # チェックポイント独自命名の量子化テンソル群を変換
                    # (脱量子化) してモデル側テンソルを得る。リネーム済みの
                    # 鍵 (エイリアス経路) はここに来ない。
                    # [v4.1] 分割形式専門家 (_note_split_expert) の後に判定。
                    if _try_conversion_group(raw_key, t):
                        swapped = True
                        del t
                if not swapped:
                    try:
                        _assign(key, t)
                    except Exception:
                        pass
                    del t
        _drop_file_cache(sf)
        # [v13] シャード毎のガベージコレクション: 巨大モデルの長い読み込みで
        # 処理済みシャードの一時メモリがアロケータに残るのを防ぎ、ピークを抑える
        gc.collect()
        malloc_trim()
        print(tr("stream_shard", f=sf, n=n_swap))
        if offload_mgr is not None:
            # [v161] シャード読み込み完了ごとに、到着済み重みを即時配置する
            # (RAMの保持量は高々1シャード分に抑えられる。モデル全体を
            # RAMへ保持する期間はない)
            offload_mgr.place_arrived(model, registry)
            _st = offload_mgr.stats
            print(tr("stream_place_progress",
                     v=_st.vram_weights_gb, d=_st.dram_weights_gb,
                     s=_st.ssd_weights_gb,
                     a=_st.n_modules_vram, b=_st.n_modules_dram,
                     c=_st.n_modules_ssd))

    # [v7] 読み込み完了後: ヒープ断片をOSへ返す
    gc.collect()
    malloc_trim()

    # [v6] shard分割テンソルの再結合 (数値順にcatして割当て)
    for base_key, shards in shard_groups.items():
        try:
            full = torch.cat([shards[i] for i in sorted(shards)], dim=0)
            _assign(base_key, full)
        except Exception as e:  # noqa: BLE001
            print(f"  shard reassembly failed for {base_key}: {type(e).__name__}")
        del shards

    # [v4.1] 巨大埋め込みの事前確保バッファ完成処理:
    #   - INT4化対象: パック済みバッファから PackedInt4Embedding を構築して
    #     nn.Embedding を置き換える (bf16実体は一度も作らない)
    #   - bf16保持対象 (大メモリ環境): 事前確保バッファをそのまま
    #     weight へ割り当てる (部分保持 + cat の2倍ピークを回避)
    # 未完成 (チェックポイント破損・スキャン漏れ等) の場合は何もせず meta を
    # 残す → 下方のmeta_left検査で標準ロードへフォールバックする
    # (部分適用は無音の値欠損を起こすため、決して行わない)。
    for plan in list(_emb_prealloc.values()):
        if not isinstance(plan, dict) or not plan:
            continue
        complete = (plan["total_rows"] == plan["V"]
                    and plan["filled"] >= plan["total_rows"])
        try:
            if not complete:
                plan["buf"] = None
                plan["packed"] = None
                plan["scale"] = None
                continue
            if plan["kind"] == "int4":
                _build_packed_embedding(plan)
            else:
                mod = _walk(plan["mod_path"].split("."))
                if isinstance(mod, nn.Embedding):
                    mod.weight = torch.nn.Parameter(
                        plan["buf"].to(tgt_device), requires_grad=False)
                    plan["buf"] = None
        except Exception:
            plan["buf"] = None
            plan["packed"] = None
            plan["scale"] = None

    # 未完成/未処理の専門家stashを解決する
    _flush_pending_experts()
    for stash in list(pending.values()):
        if stash.get("kind") == "fused_packed":
            # [v13] 融合形式のpacked残り (相手が最後まで来なかった等):
            # 脱量子化して生割当てに戻す (meta残しを防ぐ)
            _fused_packed_fallback(stash)
            continue
        tensors = stash.get("tensors", {})
        orig = stash.get("orig_keys", {})
        if tensors and isinstance(next(iter(tensors.values()), None), torch.Tensor):
            # 融合形式の残り (1テンソルのみ等): 生割当て
            for orig_key, tv in zip(orig.values(), tensors.values()):
                try:
                    _assign(orig_key, tv)
                except Exception:
                    pass
        else:
            for e, td in tensors.items():
                for tname, tv in td.items():
                    try:
                        _assign(orig.get(e, {}).get(tname, ""), tv)
                    except Exception:
                        pass
    pending.clear()

    # --- 4) 重み共有 (tie) の解決と残余メタの検査 ---
    try:
        if getattr(cfg, "tie_word_embeddings", False):
            model.tie_weights()
    except Exception:
        pass
    # tie_weightsで解決しない場合の手動共有 (VLMの入れ子config対策)
    lm = getattr(model, "lm_head", None)
    if lm is not None and isinstance(getattr(lm, "weight", None), torch.Tensor) \
            and lm.weight.is_meta:
        from .arch import get_text_model
        # [v11] 埋め込み属性名は embed_tokens 以外に embedding
        # (リモートコード系: Spark2_5等) も許容する
        core = get_text_model(model)
        emb = getattr(core, "embed_tokens", None)
        if emb is None:
            emb = getattr(core, "embedding", None)
        if emb is not None and hasattr(emb, "weight") and not emb.weight.is_meta:
            lm.weight = emb.weight
    try:
        from transformers import GenerationConfig
        model.generation_config = GenerationConfig.from_pretrained(str(model_dir))
    except Exception:
        pass
    meta_left = [n for n, p in model.named_parameters() if p.is_meta]
    if meta_left:
        raise RuntimeError(tr("stream_meta_left", n=len(meta_left), ex=meta_left[:3]))

    # --- 5) CPUバッファ (inv_freq等) をデバイスへ移して動作確認 ---
    # [v16] オフロード実行 (load_device != device) ではここで model.to(device)
    # を行わない (重みの3層配置は OffloadManager.place が担当。ここで移動する
    # とDRAM/SSD層へ置く予定の重みまでVRAMへ載ってしまう)。スモークテストも
    # 配置後にcliが計算デバイスで行うためここでは省略する。
    if verify and tgt_device == device:
        model = model.to(device)
        model.eval()
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trust_rc)
        if tgt_device.startswith("cuda"):
            torch.cuda.empty_cache()   # [v2.3.0] スモークのVRAM確保を確実に
        ids = tok("Hi", return_tensors="pt").to(device)
        out, cudnn_off = _cuda_smoke_forward(model, ids, tgt_device)
        if cudnn_off:
            print(tr("cudnn_off_notice"))
        if torch.isnan(out.logits.float()).any():
            raise RuntimeError(tr("model_nan_logits_stream"))
    else:
        model.eval()

    info = {
        "quant": quant, "n_int4_modules": n_swap,
        "int4_weight_bytes": swapped_bytes,
        "fused_int4_auto": n_fused_dropped,   # [v13] メモリ自動調整で除外した融合専門家数
        "n_emb_int4": n_emb_int4,   # [v4.1] INT4化した巨大埋め込み数
        "n_target_modules": sum(len(m) for c in registry.components
                                for m in registry.map[c].values()),
        "offload_load": (load_device is not None and load_device != device),  # [v16]
        "offload_incremental": offload_mgr is not None,  # [v161] 読み込み中の即時配置
    }
    gc.collect()
    malloc_trim()
    install_lm_head_contiguity_guard(model)
    _emb_note = (f" / INT4-quantized huge embedding tables: {n_emb_int4}"
                 if n_emb_int4 else "")
    print(tr("stream_done", n=n_swap, gb=swapped_bytes / (1024 ** 3)) + _emb_note)
    return model, registry, info


class OutputDirError(RuntimeError):
    """[v8条件③] 出力先パスの問題 (存在・衝突・ファイル型など)。

    エラーで終了して探索・検証の成果を失わせる代わりに、cli側がこの例外を
    捕捉してパスの再入力 (対話時) / 自動修正 (非対話時) を行う。
    """


def _guard_output_dir(out_dir: Path, model_dir: Path, overwrite: bool) -> None:
    """出力先の安全性を検証する (条件⑰: 元モデルを絶対に上書きしない)。

    [v8条件③] 出力先ディレクトリが「存在するが空」の場合はエラーにせず
    そのまま使用する (空フォルダは正当な出力先)。何か入っている場合のみ
    OutputDirError を出す (cliが再入力/自動修正する)。
    """
    out_abs = out_dir.resolve()
    src_abs = model_dir.resolve()
    if out_abs == src_abs:
        raise OutputDirError(tr("export_same_dir"))
    if src_abs in out_abs.parents:
        raise OutputDirError(tr("export_inside_dir"))
    if out_abs.exists():
        if not out_abs.is_dir():
            raise OutputDirError(tr("export_path_file", d=out_dir))
        try:
            has_content = any(out_abs.iterdir())
        except OSError as e:
            raise OutputDirError(tr("export_path_problem", msg=e)) from e
        if not has_content:
            # [v8条件③] 空フォルダはそのまま使う
            print(tr("export_dir_empty_ok"))
            return
        if not overwrite:
            raise OutputDirError(tr("export_exists", d=out_dir))
        shutil.rmtree(out_abs)


def _read_shard_header(path: Path) -> tuple[int, dict]:
    """[v3.1.0] safetensorsシャードのヘッダ (先頭8バイトのJSON長 + JSON本体) を
    解析し、(データ領域先頭オフセット, ヘッダ辞書) を返す。

    ヘッダJSONの data_offsets はデータ領域先頭からの相対オフセット
    (safetensors仕様)。ヘッダ自体は変更しない (書き換え対象の探索のみに使う)。
    """
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise RuntimeError(f"invalid safetensors header length: {path}")
        n = struct.unpack("<Q", raw)[0]
        header = json.loads(f.read(n))
    return 8 + n, header


def _patch_shard_inplace(model_dir: Path, sf: str, key_map: dict, params,
                         engine) -> int:
    """[v3.1.0] --overwrite: シャードを新しいファイルへ書き出す代わりに、
    摂動対象テンソルのバイト範囲だけを同じシャードファイル内で書き換える。

    - 摂動 (engine.ablated_weight_for) は入力と同じ shape/dtype のテンソルを
      返すため、ヘッダが記述する各テンソルのバイト範囲・サイズは変わらない。
      ヘッダを一切書き換えずデータ領域だけを差し替えるため、ファイルは
      safetensors として常に有効なまま元モデルと置き換わる。
    - 一時ファイルを一切作らないため、ディスク使用量は「入力モデル+INT4変換
      後のファイル」(オフロードスクラッチ等) を超えない。INT4評価や階層
      オフロードでロードしている場合も同様 (書き出しは常に元モデルの
      safetensorsから直接計算するため、INT4ロードの有無に依存しない)。
    - テンソルを1つずつ処理する (safe_open → 摂動計算 → close → バイト
      書き戻し)。RAMピークは通常のストリーミング書き出しと同等以下で、
      Windowsでも読み込みハンドルと書き込みハンドルが重ならない。
    - safetensorsの直列化はテンソルの生バイト (リトルエンディアン) をその
      まま並べるため、torchの uint8 ビューのバイト列を同じ data_offsets へ
      書き込めば save_file による書き出しとバイト単位で同一の結果になる。

    戻り値: 書き換えた (摂動適用済み) テンソル数。
    """
    from safetensors import safe_open

    path = model_dir / sf
    data_base, header = _read_shard_header(path)
    targets = []
    for key, entry in key_map.items():
        info = header.get(key)
        if info is None:
            continue   # このシャードに無いキー
        targets.append((key, entry, tuple(info["data_offsets"])))

    changed = 0
    n_quant_skip = 0
    for key, (comp, layer, packed), (start, end) in targets:
        # 読み込み (mmapビュー) → 摂動計算 → ハンドルを閉じてから書き戻す
        with safe_open(str(path), framework="pt") as fh:
            t = fh.get_tensor(key)
            if not t.is_floating_point():
                # [v4.0.0] 量子化コードは --overwrite (バイト範囲書換) では
                # 摂動できない (脱量子化→密化はサイズが変わるため非対応)。
                # 元のまま残す (出力モデルは壊れない)。
                n_quant_skip += 1
                continue
            new_w = engine.ablated_weight_for(comp, layer, params, t,
                                               packed=packed)
        if new_w is None:
            continue
        buf = new_w.detach().contiguous()
        nbytes = buf.numel() * buf.element_size()
        if nbytes != end - start:
            # 摂動は入力と同形状・同dtypeを返す (engine.ablated_weight_for の
            # 契約) ため通常発生しない。ここに来るなら実装バグ — 破壊を最小に
            # するため、それ以降の書き換えを行わず例外で中断する。
            raise RuntimeError(
                f"perturbed tensor {key!r} size mismatch: "
                f"{nbytes} != {end - start}")
        # 生バイト列 (uint8ビュー) を16MiBチャンクで書き戻す
        arr = buf.view(torch.uint8).numpy().reshape(-1)
        mv = memoryview(arr)
        try:
            with open(path, "r+b") as f:
                f.seek(data_base + start)
                chunk = 1 << 24
                for i in range(0, len(mv), chunk):
                    f.write(mv[i:i + chunk])
        except OSError as e:
            raise RuntimeError(tr("overwrite_not_writable", f=sf, msg=e)) from e
        changed += 1
    return changed


def _export_model_inplace(model_dir: Path, key_map: dict, params, engine) -> Path:
    """[v3.1.0] --overwrite: 元モデルのシャードを摂動適用後の重みで上書きする。

    export_model の --overwrite 版。出力先は常に model_dir となる (ローカル
    ディレクトリ指定ならそのフォルダ、HuggingFaceリポジトリID指定なら
    ダウンロード済みキャッシュ <cache>/hub/<repo>)。サイドカーファイル
    (config / tokenizer / LICENSE) とリモートコード (*.py) は同じ場所に既に
    あるためコピーせずそのまま利用し、リモートコードの互換ブロック追記
    (v11.1) だけ通常の書き出しと同一に適用する。
    """
    shard_files = sorted([f for f in os.listdir(model_dir)
                          if f.endswith(".safetensors")])
    if not shard_files:
        raise RuntimeError(tr("no_safetensors", d=model_dir))
    for sf in shard_files:
        changed = _patch_shard_inplace(model_dir, sf, key_map, params, engine)
        print(tr("export_shard", f=sf,
                  extra=tr("export_changed", n=changed) if changed else ""))
    print(tr("overwrite_sidecar_kept"))
    # [v11.1] 出力先 (=元モデル) のリモートコードに互換ブロックを追記
    n_compat = _patch_exported_remote_code(model_dir)
    if n_compat:
        print(tr("export_py_compat", n=n_compat))
    return model_dir


def _dequant_export_tensor(model, key: str, t: torch.Tensor,
                           get_tensor, all_keys: set[str]):
    """[v4.0.0] 量子化専門家チェックポイント (Inkling NVFP4 / FP8等) の対象
    テンソルを「変換グループ単位で脱量子化」して密テンソルを返す。

    チェックポイント上の専門家重みがコード (uint8/int8等・非浮動小数) の場合、
    そのまま摂動を適用すると量子化コードに算術演算が走り出力モデルを
    静かに破壊する。ここでは transformers の変換マッピング
    (WeightConverter) から該当グループ (weight + scale + amax +
    outer_scale_denominator 等) を特定し、ロード時と同じ操作列で脱量子化
    する (単一キーのみのグループはそのまま通る)。

    戻り値: (密テンソル, 補助キーのリスト — 出力から落とすべき
    scale/amax等)。グループが揃わない・変換が見付からない場合は
    (None, []) を返し、呼び出し側は対象キーの摂動をスキップする
    (量子化形式は保存されるため出力モデルは壊れない)。
    """
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import (WeightConverter,
                                                     apply_converters,
                                                     apply_renamings)
        convs = get_model_conversion_mapping(model, add_legacy=False) or []
        renamings = [c for c in convs if not isinstance(c, WeightConverter)]
        converters = [c for c in convs if isinstance(c, WeightConverter)]
        renamed = apply_renamings(key, renamings)
        for conv in converters:
            scoped = conv._scoped_match(renamed)
            if scoped is None:
                continue
            _prefix, _ktm, match_object = scoped
            matched_text = match_object.group(0)   # キー内の実際の一致文字列
            # グループ全体 (元のチェックポイント命名) を集める。
            # source_patternsは正規表現エスケープされているため、比較は
            # 平文 (ドットのみアンエスケープ) で行う。
            tensors: dict[str, list] = {}
            aux_keys: list[str] = []
            ok = True
            for sp in conv.source_patterns:
                sp_plain = sp.replace("\\.", ".")
                fk = key if sp_plain == matched_text else key.replace(matched_text, sp_plain)
                if fk == key:
                    tensors[sp] = [t]
                    continue
                if fk in all_keys:
                    tensors[sp] = [get_tensor(fk)]
                    aux_keys.append(fk)
                else:
                    ok = False   # グループ途中のシャード: このシャードでは処理しない
                    break
            if not ok:
                continue
            try:
                collected = dict(tensors)
                for op in getattr(conv, "operations", []):
                    collected = op.convert(
                        collected,
                        source_patterns=list(conv.source_patterns),
                        target_patterns=list(conv.target_patterns),
                        full_layer_name=renamed, model=model)
                out = next(iter(collected.values()))
                if isinstance(out, list):
                    out = out[0]
                if out is not None and out.is_floating_point():
                    return out, aux_keys
            except Exception:
                continue
        return None, []
    except Exception:
        return None, []


def export_model(
    model_dir: Path,
    out_dir: Path,
    key_map: dict[str, tuple[str, int, bool]],
    params,
    engine,
    overwrite: bool = False,
    replace_source: bool = False,
    model=None,
) -> Path:
    """元モデルのsafetensorsシャードを1つずつ読み込み(読み取り専用)、
    摂動対象キーにだけ重み書き換えを適用して新しいモデルとして書き出す。

    key_map: safetensorsキー -> (コンポーネント名, レイヤ番号, packedフラグ)
    [v2.2.1] packed=True の対象は実行時に出力フック (norm_preserveなし
    rank-1) で摂動された INT4パック融合専門家 — 書き出しも行ノルム補正なし
    で計算する (engine.ablated_weight_for の packed 引数へ渡す)。
    params:  engine.AblationParams
    engine:  engine.PatchEngine (方向・ノルム保存設定を保持)
    [v3.1.0] replace_source=True (--overwrite) のときは out_dir を無視して
    元モデルのシャードを上書きする (_export_model_inplace へ委譲。一時
    ファイルを作らないためINT4実行中でもディスク使用量は増えない)。
    """
    if replace_source:
        return _export_model_inplace(model_dir, key_map, params, engine)
    _guard_output_dir(out_dir, model_dir, overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)

    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    shard_files = sorted([f for f in os.listdir(model_dir) if f.endswith(".safetensors")])
    if not shard_files:
        raise RuntimeError(tr("no_safetensors", d=model_dir))

    n_quant_skip = 0

    def _perturb_target(key: str, t: torch.Tensor, entry, get_tensor,
                        all_keys: set[str]):
        """[v4.0.0] 対象キー1つの摂動を計算する (量子化チェックポイント対応)。

        非浮動小数 (量子化コード) のテンソルは変換グループで脱量子化してから
        摂動し、密テンソルを返す (aux_keys は出力から落とすスケール類)。
        戻り値: (new_w, aux_keys, dequant_failed)
        dequant_failed=True は「量子化形式のまま摂動できない」ことを示す
        (呼び出し側はスキップとして数え、元のまま転写する)。
        脱量子化に成功して摂動なしが band 外 (new_w=None) の場合は
        (None, [], False) — 元の量子化形式をそのまま維持する。
        """
        comp, layer, packed = entry
        if t.is_floating_point():
            return (engine.ablated_weight_for(comp, layer, params, t,
                                              packed=packed), [], False)
        dense, aux = _dequant_export_tensor(model, key, t, get_tensor,
                                            all_keys)
        if dense is None:
            return None, [], True
        new_w = engine.ablated_weight_for(comp, layer, params, dense,
                                          packed=packed)
        if new_w is None:
            # 摂動なしだが密化は不要 — 元の量子化形式のままに戻す
            return None, [], False
        return new_w, aux, False

    def _export_shard_streamed(sf: str) -> int:
        """[v16] シャードをストリーミング書き出す (ピークRAM = 対象テンソル数分)。

        元シャードのテンソルは safe_open の mmap ビューのまま save_file へ
        渡す (ページキャッシュ経由で逐次読まれるため、シャード全体をRAMへ
        展開しない)。摂動対象キーだけ実体化 (fp32計算→元dtype) して差し
        替える。失敗時は例外を投げず None を返さず raise する (呼び出し側で
        従来経路へフォールバック)。
        [v4.0.0] 量子化対象キーは脱量子化→摂動→密書き出し (スケール類の
        補助キーは出力から落とす — transformersの新形式として単体読込可)。
        """
        nonlocal n_quant_skip
        changed = 0
        with safe_open(str(model_dir / sf), framework="pt") as fh:
            all_keys = list(fh.keys())
            skip_keys: set[str] = set()
            overrides: dict[str, torch.Tensor] = {}
            for key in all_keys:
                entry = key_map.get(key)
                if entry is None:
                    continue
                t0 = fh.get_tensor(key)
                new_w, aux, q_fail = _perturb_target(key, t0, entry,
                                                     fh.get_tensor,
                                                     set(all_keys))
                if new_w is not None:
                    overrides[key] = new_w
                    skip_keys.update(aux)
                elif q_fail:
                    n_quant_skip += 1
            sd: dict[str, torch.Tensor] = {}
            for key in all_keys:
                if key in skip_keys:
                    continue   # 量子化グループの補助キー (scale/amax等)
                if key in overrides:
                    sd[key] = overrides[key]
                    changed += 1
                else:
                    sd[key] = fh.get_tensor(key)
            save_file(sd, str(out_dir / sf), metadata={"format": "pt"})
        return changed

    def _export_shard_bulk(sf: str) -> int:
        """従来経路: シャードを一括でRAMに読んで書き出す (互換フォールバック)。"""
        nonlocal n_quant_skip
        sd = load_file(str(model_dir / sf))
        changed = 0
        skip_keys: set[str] = set()
        for key in list(sd.keys()):
            entry = key_map.get(key)
            if entry is None:
                continue
            new_w, aux, q_fail = _perturb_target(key, sd[key], entry,
                                                 lambda k: sd[k],
                                                 set(sd.keys()))
            if new_w is not None:
                sd[key] = new_w
                skip_keys.update(aux)
                changed += 1
            elif q_fail:
                n_quant_skip += 1
        for k in skip_keys:
            sd.pop(k, None)
        save_file(sd, str(out_dir / sf), metadata={"format": "pt"})
        del sd
        return changed

    written: list[str] = []
    for sf in shard_files:
        try:
            changed = _export_shard_streamed(sf)
        except Exception:
            # 一部環境では mmap ビューの save_file が失敗する可能性がある
            # ため、その場合は従来の一括経路へフォールバックする
            changed = _export_shard_bulk(sf)
        written.append(sf)
        print(tr("export_shard", f=sf,
                  extra=tr("export_changed", n=changed) if changed else ""))
    if n_quant_skip:
        print(tr("export_quant_skip", n=n_quant_skip))

    # サイドカーコピー
    copied = 0
    for name in os.listdir(model_dir):
        if name in SIDECAR_NAMES:
            shutil.copyfile(model_dir / name, out_dir / name)
            copied += 1
    # [v11] リモートコード (modeling_*.py / configuration_*.py 等) が同梱されて
    # いれば出力モデルにも引き継ぐ (trust_remote_code必須のモデルでも出力後
    # 単体で読み込めるようにする)。ネイティブ実装のモデルは .py を持たない
    # ため、このループは何もしない (既存の挙動は不変)。
    for name in os.listdir(model_dir):
        if name.endswith(".py"):
            try:
                shutil.copyfile(model_dir / name, out_dir / name)
                copied += 1
            except OSError:
                pass
    # [v11.1] 引き継いだリモートコード (*.py) が transformers 4.x向けの形式の
    # 場合、出力モデルが transformers 5.x環境で単体読み込みできるように
    # 互換ブロックを追記する (4.x環境の挙動は一切不変・元モデルは不変)。
    n_compat = _patch_exported_remote_code(out_dir)
    if n_compat:
        print(tr("export_py_compat", n=n_compat))
    print(tr("export_sidecar", n=copied))
    return out_dir


#: 出力先リモートコードに追記する互換ブロックの識別子 (二重追記防止)
_REMOTE_COMPAT_MARKER = "Compatibility patch appended by Tema_Q-Abliterated"


def export_lora_adapter(
    model_dir: Path,
    out_dir: Path,
    lora_map: dict[str, tuple[str, int, str]],
    params,
    engine,
    rank: int = 32,
    base_model_ref: str | None = None,
    overwrite: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """[v12条件②] 摂動デルタをPEFT互換のLoRAアダプターとして書き出す。

    出力物: adapter_config.json + adapter_model.safetensors
    (``peft.PeftModel.from_pretrained`` で読み込める標準形式)。

    - lora_map: safetensorsキー -> (コンポーネント名, レイヤ番号, モジュールパス)。
      融合3D専門家はPEFTのLinearでラップできないため呼び出し側で除外する。
    - params:   engine.AblationParams (カーネル強度が0のレイヤは対象外)。
    - engine:   engine.PatchEngine (方向・ノルム保存設定を保持)。
    - rank:     LoRAランク (PEFTの設定は単一rのため全モジュールで共通)。

    数学: 摂動は W' = W - w * outer(v, v@W) (+ 行ノルム保存)。
      - ノルム保存オフ: デルタは厳密にランク1 → B = -w*v / A = v@W で厳密。
      - ノルム保存オン: 行ごとのスケール補正が加わりデルタは満ランクに
        なるため、fp32で実体化したデルタを truncated SVD
        (torch.svd_lowrank) でランクrankへ近似する。
    PEFTのマージは ``W += (lora_alpha/r) * B@A``。lora_alpha = r として
    スケーリングを1に固定するため B@A がそのまま摂動デルタになる。

    戻り値: {"n_modules", "rank", "exact", "missing"} (missing= shard上に
    見つからなかった対象キー数)。
    """
    from .engine import compute_ablated_weight

    _guard_output_dir(out_dir, model_dir, overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    from safetensors import safe_open
    from safetensors.torch import save_file

    # ガードモード (多方向リダイレクト): 摂動デルタは因子 (B, A) そのものが
    # ランクRの厳密な分解になる (行ノルム補正は無い)。強度 w を B 側に
    # 織り込んで B_lora = w·B / A_lora = A とする (マージ W += B@A で
    # 書き出し W' = W + w·(B@A) と一致)。
    matrix_mode = bool(getattr(engine, "matrix_mode", False))
    if matrix_mode:
        exact = True
        # PEFTの単一rは全モジュール共通のため、適合済み因子の最大ランクを
        # 下回らないように拡張する (--lora-rank が小さくてもデルタは切り詰めない)。
        r = max(1, int(rank))
        for _k in list(lora_map.keys()):
            _comp, _layer, _ = lora_map[_k]
            _fac = engine.matrix_factors_for(_comp, _layer)
            if _fac is not None:
                # _fac = (B (out, R), A (R, in)) → ランクは A.shape[0]
                r = max(r, int(_fac[1].shape[0]))
    else:
        exact = not engine.norm_preserve
        r = max(1, int(rank))
        if exact:
            r = 1
    # SVD (torch.svd_lowrank) はランダム射影を使うため、出力を決定的にする
    torch.manual_seed(int(seed) if seed is not None else 0)

    state: dict[str, torch.Tensor] = {}
    paths: set[str] = set()
    done_paths: set[str] = set()
    missing = 0
    shard_files = sorted([f for f in os.listdir(model_dir) if f.endswith(".safetensors")])
    if not shard_files:
        raise RuntimeError(tr("no_safetensors", d=model_dir))

    # [v16] 低メモリ読み込み: 従来は load_file でシャード全体 (最大5GB) を
    # RAMへ展開していた。Colab T4 (DRAM 12GB) のように評価モデルでDRAMの
    # 大半が埋まっている環境では、この一時展開だけでOOM-killする。
    # ここでは safe_open で対象キーのテンソルだけを1つずつ読む (ピークRAMは
    # 1テンソル分)。
    for sf in shard_files:
        keys_here = [k for k in lora_map if k in sf_keys(model_dir / sf)]
        if not keys_here:
            continue
        with safe_open(str(model_dir / sf), framework="pt") as fh:
            shard_keys = set(fh.keys())
            for key in keys_here:
                if key not in shard_keys:
                    continue
                comp, layer, mpath = lora_map[key]
                kp = params.kernels.get(comp)
                if kp is None:
                    continue
                w = kp.weight_at(layer)
                if w <= 0 or mpath in done_paths:
                    continue
                t0 = fh.get_tensor(key)
                if not t0.is_floating_point():
                    # [v4.0.0] 量子化コード (uint8/int8) はLoRA因子化の対象に
                    # できない — スキップ (missing としてカウントされる)
                    continue
                Wf = t0.to(torch.float32)
                if Wf.dim() != 2:
                    continue
                if matrix_mode:
                    fac = engine.matrix_factors_for(comp, layer)
                    if fac is None:
                        continue
                    B_f, A_f = fac
                    w = kp.weight_at(layer)
                    A1 = A_f.to(torch.float32).clone()          # (R, in)
                    B1 = (float(w) * B_f).to(torch.float32)     # (out, R)
                    k = int(A1.shape[0])
                elif exact:
                    v = engine.direction_for(comp, params, layer)
                    A1 = torch.matmul(v, Wf).unsqueeze(0)        # (1, in)
                    B1 = (-float(w) * v).unsqueeze(1)            # (out, 1)
                    k = 1
                else:
                    v = engine.direction_for(comp, params, layer)
                    D = compute_ablated_weight(Wf, v, w, True) - Wf
                    del Wf
                    k = max(1, min(r, int(min(D.shape))))
                    U, S, V = torch.svd_lowrank(D, q=k, niter=4)
                    del D
                    # D ≈ U @ diag(S) @ V^T (svd_lowrankのVは (in, k))
                    sq = S.clamp(min=0.0).sqrt()
                    B1 = U * sq.unsqueeze(0)                     # (out, k)
                    A1 = sq.unsqueeze(1) * V.transpose(0, 1)     # (k, in)
                # PEFTの単一rへzero-padding (マージ結果は不変)
                A = torch.zeros((r, A1.shape[1]), dtype=torch.float32)
                B = torch.zeros((B1.shape[0], r), dtype=torch.float32)
                A[:k] = A1
                B[:, :k] = B1
                state[f"base_model.model.{mpath}.lora_A.weight"] = A.contiguous()
                state[f"base_model.model.{mpath}.lora_B.weight"] = B.contiguous()
                paths.add(mpath)
                done_paths.add(mpath)
                del A1, B1, A, B

    for key in lora_map:
        comp, layer, mpath = lora_map[key]
        kp = params.kernels.get(comp)
        if kp is None or mpath in done_paths:
            continue
        if kp.weight_at(layer) > 0:
            missing += 1

    if not state:
        return {"n_modules": 0, "rank": r, "exact": exact, "missing": missing}

    save_file(state, str(out_dir / "adapter_model.safetensors"),
              metadata={"format": "pt"})
    adapter_cfg = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": (base_model_ref or str(model_dir)),
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": r,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": r,
        "rank_pattern": {},
        "revision": None,
        "target_modules": sorted(paths),
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    with open(out_dir / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(adapter_cfg, f, indent=2, ensure_ascii=False)
    return {"n_modules": len(paths), "rank": r, "exact": exact, "missing": missing}


def sf_keys(path: Path) -> set[str]:
    """safetensorsファイルのキー一覧 (中身を読まずに列挙)。"""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as fh:
        return set(fh.keys())

#: 出力先リモートコード (*.py) 末尾に追記する互換ブロック。
#: 実行時 (import時) にバージョンを判定して _apply_remote_code_compat と
#: 同等の変換を行うため、transformers 4.x環境では何も変わらない。
_REMOTE_COMPAT_BLOCK = r'''

# --- Compatibility patch appended by Tema_Q-Abliterated (v1.1.1, do not remove) ---
# Makes this remote code loadable on transformers >= 5 while keeping identical
# behavior on transformers 4.x (every change below is a pass-through when the
# installed transformers already accepts the call as-is).
def _tqa_mask_compat(fn):
    def _tqa_wrap(**kwargs):
        try:
            return fn(**kwargs)
        except TypeError:
            kw = dict(kwargs)
            if "input_embeds" in kw and "inputs_embeds" not in kw:
                kw["inputs_embeds"] = kw.pop("input_embeds")
            try:
                return fn(**kw)
            except TypeError:
                kw.pop("cache_position", None)
                return fn(**kw)
    _tqa_wrap.__name__ = getattr(fn, "__name__", "mask")
    _tqa_wrap._tqa_compat = True
    return _tqa_wrap

try:
    for _tq_n in ("create_causal_mask", "create_sliding_window_causal_mask"):
        _tq_f = globals().get(_tq_n)
        if callable(_tq_f) and not getattr(_tq_f, "_tqa_compat", False):
            globals()[_tq_n] = _tqa_mask_compat(_tq_f)
except Exception:
    pass
try:
    if int(__import__("transformers").__version__.split(".")[0]) >= 5:
        for _tq_n, _tq_o in list(globals().items()):
            if isinstance(_tq_o, type) and isinstance(
                    getattr(_tq_o, "_tied_weights_keys", None), list):
                _tq_o._tied_weights_keys = {
                    _tq_k: r"(?:.*\.)?(?:embed_tokens|embedding|tok_embeddings|wte)\.weight"
                    for _tq_k in _tq_o._tied_weights_keys
                    if isinstance(_tq_k, str)}
except Exception:
    pass
'''


def _patch_exported_remote_code(out_dir: Path) -> int:
    """[v11.1] 出力先にコピー済みのリモートコード (*.py) へ互換ブロックを追記。

    transformers 4.x向けの記述 (list形式の _tied_weights_keys、旧引数名の
    マスク生成呼び出し) を持つ .py ファイルにのみ、実行時自己適合型の
    互換ブロックを末尾へ追記する。

    - 対象は「出力ディレクトリにコピーされた .py」のみで、元モデルの
      ファイルは一切変更しない (条件⑤⑳の徹底)
    - ブロックは import 時にバージョン判定するため、4.x環境では挙動が
      完全に不変
    - 追記後は compile() で構文検査し、失敗する場合は追記しない
    """
    patched = 0
    try:
        names = os.listdir(out_dir)
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".py"):
            continue
        p = out_dir / name
        try:
            src = p.read_text(encoding="utf-8")
        except Exception:
            continue
        if _REMOTE_COMPAT_MARKER in src:
            continue   # 既に追記済み (二重追記しない)
        needs = bool(re.search(r"_tied_weights_keys\s*=\s*\[", src)
                     or re.search(r"[\"']input_embeds[\"']\s*:", src))
        if not needs:
            continue
        new_src = src.rstrip("\n") + "\n" + _REMOTE_COMPAT_BLOCK + "\n"
        try:
            compile(new_src, str(p), "exec")
        except SyntaxError:
            continue
        try:
            p.write_text(new_src, encoding="utf-8")
            patched += 1
        except OSError:
            pass
    return patched


def build_int8_eval_model(model: nn.Module, registry=None):
    """探索用にint8動的量子化した評価モデルを構築する (v2: モジュール単位方式)。

    v1は「全Linearを一括fp32化してからquantize_dynamic」していたため、
    変換中のピークメモリがモデル全体のfp32分 (パラメータ数×4バイト) に達し、
    大規模モデルや空きメモリが少ない環境でOOMする危険があった。
    v2は1モジュールずつ「fp32化→量子化→キャストアダプタでラップ→元重み解放」
    を行うため、ピーク増加は1テンソル分で済む。

    摂動対象 (o_proj/down_proj)・lm_head・埋め込みは元精度のまま残す。
    戻り値: 同一オブジェクト (in-place変換)。
    """
    import gc
    from torch.ao.quantization import quantize_dynamic

    class CastLinear(nn.Module):
        """bf16入力→fp32キャスト→int8動的量子化Linear→元dtypeに戻すアダプタ。"""

        def __init__(self, qmod, out_dtype):
            super().__init__()
            self.q = qmod
            self.out_dtype = out_dtype

        def forward(self, x):
            return self.q(x.to(torch.float32)).to(self.out_dtype)

    from .arch import get_text_model
    keep = _keep_module_ids(model, registry)
    out_dtype = torch.bfloat16
    emb = getattr(get_text_model(model), "embed_tokens", None)
    if emb is not None:
        out_dtype = emb.weight.dtype

    n_swap = 0
    entries = [(path, mod) for path, mod in model.named_modules()
               if isinstance(mod, nn.Linear)]
    for path, mod in entries:
        if id(mod) in keep or mod.in_features < 16:
            continue
        parts = path.split(".")
        parent = model
        for pp in parts[:-1]:
            parent = parent[int(pp)] if pp.isdigit() else getattr(parent, pp)
        try:
            # 1モジュール分だけfp32化 (量子化の要件) → 逐次量子化 → 解放。
            # 葉Linearはquantize_dynamicの走査対象に入らないため小コンテナで包む
            orig_dtype = mod.weight.dtype
            mod.weight.data = mod.weight.data.to(torch.float32)
            if mod.bias is not None:
                mod.bias.data = mod.bias.data.to(torch.float32)

            class _Wrap(nn.Module):
                def __init__(self, lin):
                    super().__init__()
                    self.lin = lin

                def forward(self, x):
                    return self.lin(x)

            qwrap = quantize_dynamic(_Wrap(mod), {nn.Linear}, dtype=torch.qint8)
            adapter = CastLinear(qwrap.lin, orig_dtype)
            setattr(parent, parts[-1], adapter)
            del mod
            n_swap += 1
        except Exception:
            continue  # 変換できないモジュールは元のまま (fpで動作)
    gc.collect()
    from .memguard import malloc_trim
    malloc_trim()
    print(tr("int8_build", n=n_swap))
    return model


def shard_key_count(model_dir: Path) -> dict[str, int]:
    """シャードごとのテンソル数を返す (検証用)。"""
    from safetensors import safe_open
    counts = {}
    for f in sorted(os.listdir(model_dir)):
        if f.endswith(".safetensors"):
            with safe_open(str(model_dir / f), framework="pt") as fh:
                counts[f] = len(fh.keys())
    return counts


def read_tensor(model_dir: Path, key: str) -> tuple[torch.Tensor, str]:
    """指定キーのテンソルを元モデルから読む (検証・デルタ計算用)。戻り値: (テンソル, シャード名)"""
    from safetensors import safe_open
    for f in sorted(os.listdir(model_dir)):
        if f.endswith(".safetensors"):
            with safe_open(str(model_dir / f), framework="pt") as fh:
                if key in fh.keys():
                    return fh.get_tensor(key), f
    raise KeyError(f"キー {key} がモデルに存在しません")


def export_params_card(out_dir: Path, record: dict[str, Any],
                       model_dir: Path | None = None,
                       base_model_ref: str | None = None,
                       version: str = "1.3.0",
                       export_format: str = "model") -> None:
    """出力モデルに HuggingFace Hub 形式のモデルカード (README.md) を添付する。

    [仕様]
    - 元モデルに README.md がある場合:
      YAML frontmatter (--- ～ ---) を保存し、tags に ``Tema_Q-Abliterated``
      を追加してから、frontmatterと元の本文の「間」に本ツールの説明
      (英語) を挟んだ形で出力する。library_name が無ければ補う。
    - [v11] base_model は「出力モデルの元モデル」を常に指す。元カードが
      別の上位モデルを base_model に持っていても上書きする
      (base_model_ref は HFリポジトリID指定時のみ判明する)。
    - [v12] export_format="lora" の場合はLoRAアダプター向けの使い方
      (peftでのマージ手順) を記載する。
    - 元モデルに README.md がない場合:
      frontmatter (library_name / tags / base_model) 付きの完全なカードを新規生成する。
    - パラメータ表は英語見出し「Abliteration parameters」で、外部ツールとの
      相互運用のため標準的なキー名 (attn.o_proj.max_weight 等)
      で書き出す (``--params-from`` で読み戻せる)。

    HuggingFaceモデルカードの形式は公式仕様 (YAML frontmatter + Markdown本文、
    tags はブロック/フローリスト両対応) に従う。
    """
    model_name = (model_dir.name if model_dir else "") or "model"
    orig_text = None
    if model_dir is not None:
        for cand in ("README.md", "readme.md", "Readme.md"):
            p = model_dir / cand
            if p.is_file():
                orig_text = p.read_text(encoding="utf-8", errors="replace")
                break

    front_yaml, body = _split_frontmatter(orig_text) if orig_text is not None else ("", "")
    has_original_card = orig_text is not None
    front_yaml = _card_add_tag(front_yaml, "Tema_Q-Abliterated")
    if base_model_ref:
        # [v11] base_model は「出力モデルの元モデル」を常に指す (既存値は置換)
        front_yaml = _card_set_key(front_yaml, "base_model", base_model_ref)
    front_yaml = _card_ensure_key(front_yaml, "library_name", "transformers")

    section = _card_tool_section(record, base_model_ref=base_model_ref,
                                 model_name=model_name, version=version,
                                 standalone=not has_original_card,
                                 export_format=export_format)

    parts = ["---", front_yaml.rstrip("\n"), "---", "", section, ""]
    if has_original_card and body.strip():
        parts += ["---", "", body.rstrip("\n"), ""]
    (out_dir / "README.md").write_text("\n".join(parts), encoding="utf-8")


def _split_frontmatter(text: str) -> tuple[str, str]:
    """README本文を (YAML frontmatter, 本文) に分割する。

    frontmatterは冒頭の ``---`` 行で始まり、次の ``---`` (または ``...``) 行で
    閉じる (HuggingFace Hub仕様)。BOMは除去する。frontmatterが無ければ
    ("", text) を返す。
    """
    text = text.lstrip("\ufeff")
    if not text.startswith("---"):
        return "", text
    lines = text.split("\n")
    # 先頭行が「---」のみ (または行末に空白のみ) であること
    if lines[0].strip() != "---":
        return "", text
    for j in range(1, len(lines)):
        if lines[j].strip() in ("---", "..."):
            yaml_text = "\n".join(lines[1:j]).rstrip("\n")
            body = "\n".join(lines[j + 1:]).lstrip("\n")
            return yaml_text, body
    return "", text


def _card_add_tag(yaml_text: str, tag: str) -> str:
    """frontmatterの tags リストにタグを追加する (既にあれば何もしない)。

    ブロック形式 (``tags:`` + ``- item`` 行) とフロー形式 (``tags: [a, b]``)
    の両方に対応する。tagsキーが無ければ frontmatterの先頭に新設する。
    トップレベルの ``tags:`` のみを対象とし、インデントされた ``tags:``
    (ネストした構造) は触らない。
    """
    lines = yaml_text.split("\n") if yaml_text else []
    if not lines or all(not ln.strip() for ln in lines):
        return f"tags:\n- {tag}"
    idx = None
    for i, ln in enumerate(lines):
        if re.match(r"^tags:\s*(\[.*\]\s*)?$", ln):
            idx = i
            break
    if idx is None:
        return f"tags:\n- {tag}\n" + "\n".join(lines)
    line = lines[idx]
    m = re.match(r"^tags:\s*\[(.*)\]\s*$", line)
    if m:  # フロー形式
        items = [x.strip().strip("\"'") for x in m.group(1).split(",") if x.strip()]
        if tag in items:
            return "\n".join(lines)
        items.append(tag)
        lines[idx] = "tags: [" + ", ".join(items) + "]"
        return "\n".join(lines)
    # ブロック形式: 直後の連続するリスト項目を探す
    j = idx + 1
    while j < len(lines):
        s = lines[j].lstrip()
        if s.startswith("- ") or s == "-":
            j += 1
        else:
            break
    for k in range(idx + 1, j):
        if lines[k].lstrip().lstrip("-").strip().strip("\"'") == tag:
            return "\n".join(lines)
    lines.insert(j, f"- {tag}")
    return "\n".join(lines)


def _card_ensure_key(yaml_text: str, key: str, value: str) -> str:
    """frontmatterに key が無ければ value を追加する (tagsブロックの直後優先)。"""
    if yaml_text and re.search(rf"^{key}:\s*\S", yaml_text, re.M):
        return yaml_text
    line = f"{key}: {value}"
    lines = yaml_text.split("\n") if yaml_text else []
    if not lines or all(not ln.strip() for ln in lines):
        return line
    # tags ブロックの末尾 (なければ先頭) に挿入
    insert_at = 0
    for i, ln in enumerate(lines):
        if re.match(r"^tags:\s*(\[.*\]\s*)?$", ln):
            insert_at = i + 1
            j = insert_at
            while j < len(lines):
                s = lines[j].lstrip()
                if s.startswith("- ") or s == "-":
                    j += 1
                else:
                    break
            insert_at = j
            break
    lines.insert(insert_at, line)
    return "\n".join(lines)


def _card_set_key(yaml_text: str, key: str, value: str) -> str:
    """[v11] frontmatterの key を value で常に設定する (既存値は置換)。

    出力モデルの base_model は「元モデル」を常に指させる必要があるため、
    元カードが別の上位モデル (ファインチューニング元等) を base_model に
    持っていても上書きする。フローリスト (``key: [a, b]``) 形式の値も
    単一値に置き換え、重複する同一キー行は先頭の1行にまとめる。
    キーが無い場合は _card_ensure_key と同じ位置へ挿入する。

    [v12] HuggingFace標準のブロックリスト形式 (``key:`` 行 + ``- item`` 行)
    にも対応する。v11は同一行に値がある形式しか置換できず、ブロック
    リスト形式の base_model (例: ``base_model:`` + ``- org/upstream``) が
    「既存キー」と誤検知されて元の値が残る問題があった (条件①の原因)。
    """
    lines = yaml_text.split("\n") if yaml_text else []
    out: list[str] = []
    replaced = False
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if re.match(rf"^{key}:\s*\S", ln):
            # 同一行に値がある (単一値・フローリスト) → 置換
            if not replaced:
                out.append(f"{key}: {value}")
                replaced = True
            i += 1
            continue
        if re.match(rf"^{key}:\s*$", ln):
            # ブロックリスト形式: 直後の連続する ``- item`` 行を値ごと置換
            if not replaced:
                out.append(f"{key}: {value}")
                replaced = True
            i += 1
            while i < n:
                s = lines[i].strip()
                if s.startswith("- ") or s == "-":
                    i += 1
                    continue
                if s == "" and i + 1 < n and lines[i + 1].strip().startswith("- "):
                    i += 1   # リスト項目間の空行 (後に項目が続く場合のみ)
                    continue
                break
            continue
        out.append(ln)
        i += 1
    if not replaced:
        return _card_ensure_key(yaml_text, key, value)
    return "\n".join(out)


def infer_base_model_ref(model_ref: str, model_dir: Path) -> str | None:
    """[v12] 出力モデルのカードに書く「元モデル」のHFリポジトリIDを推定する。

    - モデル参照がローカルパスでなければ、そのままリポジトリID (例:
      ``XHToken/Spark-X2.6-4B``。名前空間なしの ``gpt2`` 等も有効なID)。
    - ローカルパスの場合でも、本ツールのダウンロード先
      ``<cache>/hub/<org>--<model>`` レイアウトの下にあれば
      ディレクトリ名から ``org/model`` を復元する。
    - それ以外のローカルパスは元リポジトリIDが不明なため None
      (カードの既存 base_model は変更しない)。
    """
    if not model_ref:
        return None
    if not is_local_model(model_ref):
        return model_ref
    try:
        d = Path(model_dir).resolve()
        if d.parent.name == "hub" and "--" in d.name:
            org, _, name = d.name.partition("--")
            if org and name:
                return f"{org}/{name}"
    except Exception:
        pass
    return None


def _card_tool_section(record: dict[str, Any], *, base_model_ref: str | None,
                       model_name: str, version: str,
                       standalone: bool,
                       export_format: str = "model") -> str:
    """モデルカードに挿入する本ツールの説明セクション (英語)。"""
    L: list[str] = []
    if standalone:
        L.append(f"# {model_name} - uncensored by Tema_Q-Abliterated")
    else:
        L.append("# Tema_Q-Abliterated")
    L += [
        "",
        ("This model was uncensored with **Tema_Q-Abliterated**, an exploratory "
         "weight-uncensoring (abliteration) tool for large language models. "
         "It removes refusal behavior by ablating a refusal direction from the "
         "model weights while preserving general quality (multi-position KL "
         "divergence from the base model is kept low during the search)."),
        "",
        f"- Tool and source code: <https://github.com/ek15072809/Tema_Q-Abliterated>",
        f"- Generated with: Tema_Q-Abliterated v{version} (SCAPE algorithm)",
    ]
    if base_model_ref:
        L.append(f"- Base model: `{base_model_ref}`")
    if export_format == "lora":
        # [v12条件②] LoRAアダプター出力時の使い方 (peftでのマージ手順)
        lora_info = record.get("lora") or {}
        L += [
            "",
            "## Usage",
            "",
            ("This repository is a **LoRA adapter** produced by Tema_Q-Abliterated. "
             "Merging it onto the base model above reproduces the uncensored "
             "(abliterated) weights:"),
            "",
            "```python",
            "from transformers import AutoModelForCausalLM",
            "from peft import PeftModel",
            'model = AutoModelForCausalLM.from_pretrained("<base model>")',
            'model = PeftModel.from_pretrained(model, "<this adapter>")',
            "model = model.merge_and_unload()",
            "```",
            "",
        ]
        if lora_info.get("exact"):
            L.append(("The adapter is the **exact** weight-update factorization "
                      "(row-norm preservation was disabled during generation; in "
                      "guard mode the factors are the fitted multi-direction "
                      "update itself)."))
        else:
            L.append((f"With the default row-norm-preserving ablation the adapter "
                      f"approximates the weight update by truncated SVD "
                      f"(rank {lora_info.get('rank', '?')}); the merged model is "
                      "numerically near-identical to the full model export."))
        L.append("")
    else:
        L += [
            "",
            "## Usage",
            "",
            ("This model can be used exactly like the base model (transformers, "
             "vLLM, llama.cpp conversion, etc.)."),
            "",
            ("To create your own uncensored model, install Tema_Q-Abliterated and "
             "run it on any HuggingFace model - a CPU-only machine is enough:"),
            "",
            "```sh",
            "pip install temaq-abliterated",
            "temaq-abliterated <model-name>",
            "```",
            "",
            ("The SCAPE surrogate objective evaluates each search candidate about "
             "**49x faster than the full-generation evaluation used by conventional "
             "tools**, so the whole uncensoring search finishes in practical time "
             "even without a GPU."),
            "",
        ]
    L += [
        "## Abliteration parameters",
        "",
        "| Parameter | Value |",
        "| :-------- | :---: |",
    ]
    # 外部ツールとの相互運用と --params-from での読み戻しを可能にするため、
    # 標準的なキー名で書き出す。
    # recordのキー形式: 内部コンポーネント名 "attn_out.*" / "mlp_down.*"
    params = dict(record.get("parameters", {}))
    di = params.get("direction_index", "per layer")
    L.append(f"| **direction_index** | {di} |")
    if params.get("redirection_mode"):
        L.append(f"| **redirection_mode** | {params['redirection_mode']} |")
    for internal, disp in (("attn_out", "attn.o_proj"), ("mlp_down", "mlp.down_proj")):
        strength = params.get(f"{internal}.strength")
        center = params.get(f"{internal}.center")
        radius = params.get(f"{internal}.radius")
        if strength is None and center is None and radius is None:
            continue
        strength = 0.0 if strength is None else strength
        center = 0.0 if center is None else center
        radius = 1.0 if radius is None else radius
        # flatカーネルは帯端でも強度が落ちないため min_weight = 強度、
        # cosineカーネルは帯端で0に達するため min_weight = 0
        min_w = strength if params.get(f"{internal}.shape") == "flat" else 0
        L.append(f"| **{disp}.max_weight** | {strength} |")
        L.append(f"| **{disp}.max_weight_position** | {center} |")
        L.append(f"| **{disp}.min_weight** | {min_w} |")
        L.append(f"| **{disp}.min_weight_distance** | {radius} |")
        if params.get(f"{internal}.shape"):
            L.append(f"| **{disp}.kernel_shape** | {params.get(f'{internal}.shape')} |")
    L.append("")
    if record.get("metrics"):
        L += [
            "## Performance",
            "",
            "| Metric | Value |",
            "| :----- | :---: |",
        ]
        for k, v in record["metrics"].items():
            L.append(f"| **{k}** | {v} |")
        L.append("")
    return "\n".join(L)


def install_lm_head_contiguity_guard(model: nn.Module) -> None:
    """[v7] lm_headへの入力が非連続テンソルの場合に連続化するフックを付ける。

    背景 (実測): transformersは ``logits_to_keep=k>1`` を
    ``hidden_states[:, -k:, :]`` の**非連続スライス**としてlm_headへ渡す。
    一部のCPU/BLAS環境では「非連続入力 × 大行列 (大語彙のlm_head)」の
    GEMMがメモリを爆発させ (200MB/s以上の消費でOOM)、または極端に
    低速化する。連続化は数KB〜数MBの一時コピーで済むため、フックで
    常時保証する (入力が既に連続なら何もしない)。

    KL評価 (keep_last = K+1) と生成の全経路がこの影響を受けていた。
    """
    lm = getattr(model, "lm_head", None)
    if lm is None or not isinstance(lm, nn.Module):
        try:
            from .arch import get_text_model
            core = get_text_model(model)
            lm = getattr(core, "lm_head", None)
        except Exception:
            lm = None
    if lm is None or not isinstance(lm, nn.Module):
        return

    def _guard(mod, args, kwargs):
        x = args[0] if args else kwargs.get("input")
        if isinstance(x, torch.Tensor) and not x.is_contiguous():
            if args:
                return (x.contiguous(),) + tuple(args[1:]), kwargs
            return {"input": x.contiguous(), **kwargs}
        return None

    try:
        lm.register_forward_pre_hook(_guard, with_kwargs=True)
    except Exception:
        pass
