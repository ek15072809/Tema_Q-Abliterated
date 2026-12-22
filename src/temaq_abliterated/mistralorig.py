# -*- coding: utf-8 -*-
"""Mistralオリジナル配布形式 (params.json + consolidated*.safetensors) の対応層。

[v5] mistralai の一部のリポジトリ (例: NemoChonk-Nano-95B-A7B-Preview =
Mistral 5 Nano) は transformers用の HF形式 (config.json + model-*.safetensors)
ではなく、Mistralネイティブ形式:

    params.json                     … アーキテクチャパラメータ (mistral-common形式)
    tekken.json                     … Mistral tekken トークナイザ語彙
    consolidated-0000X-of-0000N.safetensors … 重みシャード
    consolidated.safetensors.index.json     … シャードインデックス

で配布される (vLLMフォーク前提の配布)。transformersはこの形式を直接
読めないため、本モジュールは検出→変換 (HF形式ディレクトリの生成) を行う:

  1. params.json を解析してアーキテクチャを分類する
     - 従来型 (dense Mistral系: dim/n_layers/n_heads/... の基本キーのみ)
       → 実際に読み込み可能な config.json (model_type="mistral") を生成し、
         重み鍵を古典的マッピング (wq→q_proj 等) で変換する。
     - 新世代ハイブリッド (Mistral 5 / "mistral_large5": gdp・dsa・
       shortcut MoE (expert_latent_dim)・wide_residual・mtp・vision_encoder
       のいずれかを持つ = NemoChonk系)
       → 忠実な config.json (model_type="mistral_large5"、解析した全キーを
         保持) を生成し、重み鍵を Mistral公式 vLLMフォーク (mistral/
       Mistral5-NemoChonk-Preview の map_ml5_weight_name) と同じマッピングで
         変換する。MXFP4専門家 (experts.{e}.w1.weight + weight_scale) や
         fp8スケール (qscale_weight) は「そのまま」転写する (脱量子化は
         実装側の担当)。
  2. consolidated*.safetensors をシャードごとにストリーミング変換して
     model-0000X-of-0000N.safetensors + model.safetensors.index.json を書く
     (テンソルのdtype・内容は一切変更しない)。
  3. tekken.json をコピーする。transformers>=5.x の Mistral統合
     (tokenization_mistral_common) が使える環境 (mistral_common導入済み) では
     tokenizer.json/tokenizer_config.json も生成する。無ければ tekken.json
     のコピーのみ (AutoTokenizerはtekken.jsonを直接消費できる)。
  4. LICENSE / README.md を引き継ぐ (派生モデルのライセンス継承のため)。

変換先は「元ディレクトリの隣 (-hf接尾辞)」または hubキャッシュ内の
「<repo>--hf」であり、元モデルは一切変更しない (条件⑤)。

新世代アーキテクチャ (mistral_large5) は現行transformersに実装が存在しない
(本執筆時点の確認: transformers 5.27系に mistral_large5 なし) ため、変換後
ディレクトリは「実装が1つ揃えば読み込み可能」な状態になる。実装チェックは
ensure_loadable_model() が行い、未実装モデル型には具体的な案内を出す。
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from .msg import tr

# ------------------------------------------------------------ 検出

_CONSOLIDATED_RE = re.compile(r"^consolidated-\d+-of-\d+\.safetensors$")


def is_mistral_original(model_dir: Path) -> bool:
    """ディレクトリが Mistralオリジナル配布形式かどうか。

    条件: params.json + consolidated-*.safetensors が存在し、
    config.json が存在しない (HF形式なら何もしない)。
    """
    try:
        p = Path(model_dir)
        if not p.is_dir():
            return False
        if (p / "config.json").exists():
            return False
        if not (p / "params.json").exists():
            return False
        return any(_CONSOLIDATED_RE.match(f.name) for f in p.iterdir())
    except Exception:
        return False


def load_params(model_dir: Path) -> dict[str, Any]:
    with open(Path(model_dir) / "params.json", encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------ アーキテクチャ分類

#: 従来型 (dense) Mistral と判断できる基本キー集合。これ以外の構造キー
#: (gdp/dsa/moe/mtp/wide_residual/vision_encoder/quantization/converted等)
#: が「実質値」で存在する場合は新世代ハイブリッド扱い。
_NOVEL_KEYS = (
    "gdp", "dsa", "moe", "mtp", "hybrid_layer_pattern", "wide_residual",
    "vision_encoder", "quantization", "converted", "residual",
)


def is_novel_architecture(params: dict[str, Any]) -> bool:
    """params.json が新世代ハイブリッド (Mistral 5 / mistral_large5系) か。

    gdp / dsa / shortcut MoE / wide_residual / MTP / vision / 量子化実施
    (converted) のいずれかが実質値で存在すれば新世代 (NemoChonk系)。
    従来型の null 値キー (例: "yarn": null, "kv_sharing": null) は無視。
    """
    for k in _NOVEL_KEYS:
        v = params.get(k)
        if v is None:
            continue
        if isinstance(v, dict) and not v:
            continue
        if isinstance(v, (list, str)) and len(v) == 0:
            continue
        return True
    return False


def model_type_for(params: dict[str, Any]) -> str:
    return "mistral_large5" if is_novel_architecture(params) else "mistral"


# ------------------------------------------------------------ config生成

def _config_classic(params: dict[str, Any]) -> dict[str, Any]:
    """従来型 (dense Mistral) のHF config.json を生成する。"""
    cfg = {
        "architectures": ["MistralForCausalLM"],
        "model_type": "mistral",
        "hidden_size": int(params["dim"]),
        "intermediate_size": int(params["hidden_dim"]),
        "num_hidden_layers": int(params["n_layers"]),
        "num_attention_heads": int(params["n_heads"]),
        "num_key_value_heads": int(params.get("n_kv_heads") or params["n_heads"]),
        "head_dim": int(params.get("head_dim") or 0) or None,
        "vocab_size": int(params["vocab_size"]),
        "max_position_embeddings": int(params.get("max_position_embeddings") or 32768),
        "rms_norm_eps": float(params.get("norm_eps", 1e-5)),
        "rope_theta": float(params.get("rope_theta", 10000.0)),
        "sliding_window": params.get("sliding_window"),
        "tie_word_embeddings": bool(params.get("tied_embeddings", False)),
        "torch_dtype": "bfloat16",
    }
    cfg = {k: v for k, v in cfg.items() if v is not None}
    return cfg


def _config_novel(params: dict[str, Any]) -> dict[str, Any]:
    """新世代ハイブリッド (mistral_large5系) の忠実な config.json を生成する。

    実装はまだtransformersに存在しないため、ここでは「params.jsonの内容を
    そのまま構造化した」configを書く。将来 transformersが mistral_large5 を
    実装した際 (またはコミュニティのリモートコード modelingファイルを
    ディレクトリへ置いた際) に読み込み可能な状態にする。
    """
    cfg = {
        "architectures": ["MistralLarge5ForCausalLM"],
        "model_type": "mistral_large5",
        # mistral-common形式のキーをそのまま残す (実装側の解釈に委ねる)。
        **{k: v for k, v in params.items()},
        "torch_dtype": "bfloat16",
    }
    return cfg


# ------------------------------------------------------------ 重み鍵マッピング

def _rename_classic(key: str) -> str | None:
    """従来型Mistralの鍵をHF形式へ (既知の命名のみ。未知はそのまま通す)。"""
    m = re.match(r"^layers\.(\d+)\.(.*)$", key)
    if m is None:
        if key == "tok_embeddings.weight":
            return "model.embed_tokens.weight"
        if key == "norm.weight":
            return "model.norm.weight"
        if key == "output.weight":
            return "lm_head.weight"
        return key
    n, rest = m.group(1), m.group(2)
    table = [
        ("attention_norm.", f"model.layers.{n}.input_layernorm."),
        ("ffn_norm.", f"model.layers.{n}.post_attention_layernorm."),
        ("attention.wq.", f"model.layers.{n}.self_attn.q_proj."),
        ("attention.wk.", f"model.layers.{n}.self_attn.k_proj."),
        ("attention.wv.", f"model.layers.{n}.self_attn.v_proj."),
        ("attention.wo.", f"model.layers.{n}.self_attn.o_proj."),
        ("attention.", f"model.layers.{n}.self_attn."),
        ("ffn.gate.w1.", f"model.layers.{n}.mlp.gate_proj."),
        ("ffn.gate.w3.", f"model.layers.{n}.mlp.up_proj."),
        ("ffn.w2.", f"model.layers.{n}.mlp.down_proj."),
        ("ffn.", f"model.layers.{n}.mlp."),
    ]
    for prefix, repl in table:
        if rest.startswith(prefix):
            return repl + rest[len(prefix):]
    return f"model.layers.{n}." + rest


def _rename_novel(key: str) -> str | None:
    """新世代 (mistral_large5) の鍵を Mistral公式vLLMフォークと同じ規則で変換。

    mistral/Mistral5-NemoChonk-Preview (vLLMフォーク) の
    map_ml5_weight_name / _map_ml5_layer_subname と同一の対応。
    戻り値 None = 読み込み対象外 (MTPドラフタ・vision塔の量子化器等)。
    """
    if key.startswith("mtp_"):
        return None   # MTPドラフタ: 推論時に学習済み実装が必要 (現時点では保持のみ)
    if ".image_tokens_fake_quantizer" in key:
        return None
    if key.startswith(("vision_encoder.", "mm_projector.", "vision_tower.",
                       "multimodal_projector.", "image_tokens_fake_quantizer.")):
        return None   # vision塔: 本ツールはテキスト経路のみ摂動する
    if key in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if key == "norm.weight":
        return "model.norm.weight"
    if key == "output.weight":
        return "lm_head.weight"
    if key == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    m = re.match(r"^layers\.(\d+)\.(.*)$", key)
    if m is None:
        if key.startswith(("gate.", "router_biases", "routed_expert_",
                           "shared_experts.", "experts.")):
            return "model." + key
        return key
    n, rest = m.group(1), m.group(2)
    layer = f"model.layers.{n}"

    # 広残差接続のlogit (attention_connection / ffn_connection)
    cm = re.match(r"^(attention|ffn)_connection\.(reader|writer)\.(.+)$", rest)
    if cm is not None:
        branch, kind, tail = cm.groups()
        wr = "attention_wide_residual" if branch == "attention" else "ffn_wide_residual"
        # reader.read_logit / writer.write_logit / writer.discount.retention_logit
        return f"{layer}.{wr}.{kind}_{tail}"

    if rest.startswith("attention_norm."):
        return f"{layer}.input_layernorm." + rest[len("attention_norm."):]
    if rest.startswith("ffn_norm."):
        return f"{layer}.post_attention_layernorm." + rest[len("ffn_norm."):]
    if rest.startswith("shortcut_moe_pre_norm."):
        return f"{layer}.mlp.shortcut_norm." + rest[len("shortcut_moe_pre_norm."):]
    if rest == "attention.decay.A_log":
        return f"{layer}.self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return f"{layer}.self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return f"{layer}.self_attn.o_proj." + rest[len("attention.wo."):]
    if rest.startswith("attention."):
        return f"{layer}.self_attn." + rest[len("attention."):]
    if rest.startswith("ffn.ffn."):
        return f"{layer}.mlp." + rest[len("ffn.ffn."):]
    if rest.startswith("feed_forward."):
        return f"{layer}.mlp." + rest[len("feed_forward."):]
    if rest.startswith(("gate.", "router_biases", "routed_expert_",
                       "shared_experts.", "experts.")):
        return f"{layer}.mlp." + rest
    return f"{layer}." + rest


# ------------------------------------------------------------ 変換本体

def convert_mistral_original(model_dir: Path, out_dir: Path) -> Path:
    """オリジナル形式ディレクトリをHF形式ディレクトリへ変換する。

    元ディレクトリは一切変更しない。テンソルの内容・dtypeは不変
    (リネームのみ)。戻り値: 変換先ディレクトリ。
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    params = load_params(model_dir)
    novel = is_novel_architecture(params)
    rename = _rename_novel if novel else _rename_classic

    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1) config.json ---
    cfg = _config_novel(params) if novel else _config_classic(params)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    # --- 2) シャード変換 (ストリーミング。dtype・値は不変) ---
    shard_files = sorted(f for f in model_dir.iterdir()
                         if _CONSOLIDATED_RE.match(f.name))
    if not shard_files:
        raise RuntimeError(tr("mistralorig_no_shards", d=str(model_dir)))
    total = len(shard_files)
    weight_map: dict[str, str] = {}
    for i, sf in enumerate(shard_files, start=1):
        out_name = f"model-{i:05d}-of-{total:05d}.safetensors"
        with safe_open(str(sf), framework="pt") as fh:
            sd = {}
            for key in fh.keys():
                new = rename(key)
                if new is None:
                    continue
                sd[new] = fh.get_tensor(key)
                weight_map[new] = out_name
        save_file(sd, str(out_dir / out_name), metadata={"format": "pt"})
        del sd
        print(tr("mistralorig_shard", src=sf.name, dst=out_name, n=len(weight_map)))
    with open(out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map},
                  f, indent=2)

    # --- 3) トークナイザ (tekken) ---
    tok_done = _convert_tekken(model_dir, out_dir)
    # ソースに HF形式のトークナイザサイドカー (tokenizer.json等) が同梱されて
    # いる場合は引き継ぐ (オリジナル形式本来は tekken.json のみだが、
    # コミュニティ再パックでは併存することがある)。
    for name in ("tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.json", "merges.txt",
                 "chat_template.jinja", "chat_template.json"):
        src = model_dir / name
        if src.exists():
            shutil.copyfile(src, out_dir / name)

    # --- 4) サイドカー (ライセンス継承・参照用) ---
    for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "README.md",
                 "NOTICE", "COPYING"):
        src = model_dir / name
        if src.exists():
            shutil.copyfile(src, out_dir / name)
    shutil.copyfile(model_dir / "params.json", out_dir / "params.json.orig")

    kind = tr("mistralorig_kind_novel") if novel else tr("mistralorig_kind_classic")
    print(tr("mistralorig_done", src=str(model_dir), dst=str(out_dir),
             kind=kind, tok=tok_done))
    return out_dir


def _convert_tekken(model_dir: Path, out_dir: Path) -> str:
    """tekken.json を引き継ぎ、可能なら tokenizer.json も生成する。

    transformers>=5.x は Mistral統合で tekken.json を直接消費できる
    (mistral_common 導入環境)。mistral_commonがあれば HF形式の
    tokenizer.json + tokenizer_config.json を生成し、無ければ
    tekken.json のコピーのみで終わる (AutoTokenizerが直接読めるため)。
    """
    tk = Path(model_dir) / "tekken.json"
    if not tk.exists():
        return tr("mistralorig_tok_none")
    shutil.copyfile(tk, Path(out_dir) / "tekken.json")
    try:
        from transformers.integrations.mistral import convert_tekken_tokenizer
        backend = convert_tekken_tokenizer(str(tk))
        backend.save_pretrained(str(out_dir))
        return tr("mistralorig_tok_converted")
    except Exception:
        return tr("mistralorig_tok_kept")


# ------------------------------------------------------------ 実装可用性チェック

def ensure_loadable_model(model_dir: Path) -> None:
    """変換済みモデルが現在のtransformersで読み込み可能か (model_type登録確認)。

    未登録の model_type (例: mistral_large5 — 本執筆時点でtransformersに
    実装なし) の場合は案内付きのエラー。auto_map (リモートコード) を持つ
    場合は常に読み込み可能とみなす (既存経路で処理される)。
    """
    try:
        with open(Path(model_dir) / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return
    if cfg.get("auto_map"):
        return
    model_type = str(cfg.get("model_type", ""))
    if not model_type:
        return
    try:
        from transformers import models as _models
        import importlib
        mod = importlib.import_module(f"transformers.models.{model_type}")
        _ = mod
        return   # 登録済み (例: mistral / nemotron_h)
    except ImportError:
        pass
    except Exception:
        return
    raise RuntimeError(tr("mistralorig_unsupported",
                           mt=model_type, d=str(model_dir)))
