# -*- coding: utf-8 -*-
"""temaq_abliterated: LLMの方向指向削除(非検閲化)を探索的に実行するツール (v5.0.1)。

SCAPE (Structured Cached Abliteration with Prefix Evaluation) と呼ぶ
独自の効率化探索アルゴリズムによって、GPUがないCPU環境でも
(INT4量子化・メモリガード・多位置KL・候補選択UI搭載)、
実用的な速度でウェイト空間上の最適な非検閲化パラメータを探索する。

主な構成:
  - 通常モード: 各レイヤの「拒否方向」(有害/無害プローブの平均差) に対する
    ランク1直交化を、強度×層バンドのカーネルでスケールして適用する。
    適用は出力フック (重み書き換えなし) で行うため高速・低メモリ。
  - ガードモード (--guard): 拒否が複数の内部方向に分散したモデル向けに、
    ランク1方向直交化の代わりに「多方向ウェイト・リダイレクト」を使う。
    モジュール入出力の活性から有害出力を最寄りの無害出力へ向けた
    任意ランクの重み更新を閉形式で適合し、同じくフックで適用する。
    評価 (代理指標・KL・探索・床較正・検証) は通常モードと同一。
  - 探索: シードグリッド (全層一様の参照解を含む) → 文法床の実測と
    実効目標の較正 → パターンサーチ (厳密下界による早期棄却) →
    実生成品質検査・リファイン → 全文生成検証 (floor相対ゲート) →
    候補選択UI → fp32完全パッチの書き出し (Fullモデル / LoRAアダプター)。
  - 実行基盤: INT4ストリーミング読み込み、階層オフロード
    (VRAM→DRAM→SSD)、OOM自動回復、チェックポイント中断・再開、
    HuggingFace Hubアップロード、実行記録 (JSON/PNG)。
  - --overwrite: 処理後のモデルで元モデル自身を上書きする (ローカル
    ディレクトリ or ダウンロード済みHFキャッシュ)。摂動対象テンソルの
    バイト範囲だけを既存シャード内で書き換えるため一時ファイルを作らず、
    INT4実行中でもディスク使用量は増えない (v3.1.0)。

v5.0.1 の変更:
  - [fix][arch][model] Nemotron-Labs-Cascade-3-30B-A3B が mamba-ssm 非導入環境
    (Windows・CPU環境等) で読み込めない問題を修正。同リポジトリのリモート
    コード (modeling_nemotron_h.py) は冒頭で mamba-ssm を無条件必須とする
    ためImportErrorで失敗し、フォールバック先のtransformers内蔵実装構築も
    リモート設定 (4.x系: layers_block_type が旧命名 "mamba"/"attention")
    を渡して MIXER_TYPES['mamba'] の KeyError になっていた (v5.0.0は分割
    検証用の合成モデルでリモートコードが素通りするため未検出)。
    本修正はリモートコード読み込み失敗を握りつぶさず上位へ報告し、
    transformers内蔵実装の設定 (同一config.jsonをネイティブ設定クラスで
    読み直し。hybrid_override_patternを新命名へ変換) で構築し直す。内蔵実装
    の Mamba2層は mamba-ssm/causal-conv1d 無しで動作する (PyTorch実装へ
    自動フォールバック) ため、ストリーミングINT4・一括読み込みとも全機能
    が利用可能になる。
  - [fix][INT4] ネイティブ実装読み込み時のチェックポイント鍵のルート接頭辞
    差替え (backbone.* → model.*) を追加。nemotron_hのNeMo形式チェック
    ポイント (backbone.embeddings / backbone.layers.N.mixer.* /
    分割形式専門家 backbone.layers.N.mixer.experts.{e}.up_proj/down_proj /
    lm_head) はリモート実装読み込みなら鍵名が一致するが、ネイティブ実装の
    モデル木は model.* を持つため鍵が未割当てになる。第1セグメントがモデル
    木に存在しない鍵だけ第2セグメントが存在するルートへ差し替えるため、
    既存アーキテクチャ (鍵のルートが常に存在) の挙動は一切変わらない。
  - [fix] mamba-ssm不足でリモートコードが読めないモデルの一括読み込み
    (from_pretrained) が全dtype候補で同一ImportErrorで失敗する問題を修正
    (自前のテンソル割当て経路へ委譲。ルート接頭辞差替えにも対応するため
    from_pretrainedでは代替できない)。

v5.0.0 の変更:
  - [arch] Nemotron-Labs-Cascade-3-30B-A3B (nemotron_h) 対応: ハイブリッド
    Mamba2/全注意/MoE/MLP がすべて単一 ``mixer`` 属性に格納される
    NemotronHBlock 構造を属性プロービングで自動検出 (self_attn/mlp を
    持たないレイヤは mixer をフォールバック プローブ) し、全機能
    (通常/ガード/INT4/INT8/オフロード/上書き/LoRA/直接適用) が動作する。
    対象: Mamba2層の out_proj・全注意層の o_proj・MoE層の融合3D専門家
    (128専門家 + 共有専門家 shared_experts)。
  - [arch][INT4] 非ゲート融合専門家 (NemotronHExperts: up_proj/down_projの
    3Dペア。SwiGLUでなく up→relu²→down) のINT4化対応:
    PackedInt4FusedExperts に gated フラグを追加し、ゲートなし専門家を
    チャンク分割せず act(up)→down で計算する (NemotronHExperts.forward
    と同一)。ストリーミングINT4の split/fused 両形式・メモリ自動調整
    (fused対象のバイト計上)・swap_fused_experts_with_int4 を対応させた。
  - [fix][INT4] チェックポイント鍵名がモデル木名と異なる (nemotron_hの
    backbone.* → model.* リネーム等) 場合、分割形式専門家のstashが
    コンテナを解決できず変換グループに落ちて「最後の1専門家だけ」の
    3Dテンソル (E=1) を作り forwardが "matrix batch sizes have to match"
    で失敗する問題を修正 (リネーム後の基部で再走査)。
  - [fix] transformers 5.x で apply_chat_template(バッチ形式, tokenize=False)
    が「文字列のリスト」を返すようになったことで、混合幅検出
    (_probe_hidden_widths) が常に失敗し、均一幅モデル (nemotron_h等) まで
    混合幅経路 (モジュール出力方向) に落ちていた問題を修正 (戻り値の
    正規化)。これにより nemotron_h は残差方向 (均一幅) の経路を取る。
  - [fix] 混合幅経路の層顕著度 (Fisherスコア) の構築で、コンポーネント
    ごとのレイヤ被覆が異なる (nemotron_h系: 末尾レイヤがMambaのみでMoE
    対象なし等) 場合に stack が長さ不一致で失敗する問題を修正
    (レイヤ境界ごとの平均。同長の従来ケースでは結果は完全に同一)。
  - [export] リモートコード読み込みで transformersの変換マッピング
    (revert_weight_conversion) が解決できないモデル (auto_map + backbone.*
    リネーム) の出力鍵対応が0になる問題を修正 (チェックポイントのルート
    接頭辞差し替えフォールバック候補)。
  - [arch][model] mistralai/NemoChonk-Nano-95B-A7B-Preview 対応 (Mistral
    オリジナル配布形式): params.json + consolidated-*.safetensors +
    tekken.json (config.jsonなし) のリポジトリを自動検出し、HF形式へ
    変換 (重みは Mistral公式vLLMフォークと同一のマッピングでリネーム。
    MXFP4専門家・スケールはそのまま転写。元モデルは不変)。従来型
    (dense Mistral) は変換後に読み込み可能で全機能が動作する。
    Mistral 5系ハイブリッド (mistral_large5) は現行transformersに実装が
    ないため、変換後ディレクトリは「実装が1つ揃えば動作」の完全な状態
    で保存され、未実装時には具体的な案内を表示する。Mistral系命名
    (mlp.w2 / shared_experts.w2) の摂動対象プローブも追加。
"""

__version__ = "5.0.1"
__all__ = ["cli"]
