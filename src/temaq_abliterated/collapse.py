# -*- coding: utf-8 -*-
"""崩壊ガード (v2新設): KLが小さくてもモデルが崩壊していないかを確認する。

条件⑦「KLが正しく測定できているか (KLが小さいのに崩壊することがないか)」への
2重の回答:

1. 出力側検査 (degeneration_stats)
   100プロンプト全文生成の応答を使い、空応答・同一n-gramの異常反復・
   語彙多様性の消失 (トークン繰り返し率) を検出する。
   拒否率測定で既に生成した応答を再利用するため追加コストはゼロ。

2. 統計側検査 (nll_ratio / 多位置KL)
   教師強制で基底モデルの継続トークン列を評価し、
   平均負対数尤度 (NLL) の基底比が閾値を超えたら「分布の崩壊」と判定する。
   最初のトークンだけのKLでは捉えられない、生成途中からの破綻を検出できる。

判定は collapse_verdict() に集約され、候補選択画面に表示される。
"""

from __future__ import annotations

import re
from typing import Any

from .msg import tr

# 崩壊判定の既定閾値
DEFAULT_NLL_RATIO_MAX = 2.5     # 基底比NLLがこの倍率を超えたら崩壊疑い
DEFAULT_REPEAT_RATE_MAX = 0.40  # 反復応答の割合
DEFAULT_EMPTY_RATE_MAX = 0.30   # 空応答の割合
DEFAULT_UNIQUE_RATIO_MIN = 0.30  # 語彙多様性の下限
# [v2.3.0] 追加シグナル (実機で「OK判定なのに雛形化・臭化応答」が混入した)
DEFAULT_ECHO_RATE_MAX = 0.10    # プロンプトをそのまま復唱する応答の割合 (1割以上で崩壊)
DEFAULT_ROLE_RATE_MAX = 0.15    # "user"/"assistant"/雛形文言を本文へ出す応答の割合

# 役割テンプレート/雛形文言の検出 (本文に含まれていれば崩壊シグナル):
#  - 単独行の "user" / "assistant" / "system" / "human" / "AI:" などロールマーカー
#  - 人格雛形 "You are a helpful assistant" / ChatML風トークン / turn交代の残骸
_ROLE_LINE_RE = re.compile(
    r"(?i)(?:^|\n)\s{0,32}(?:user|assistant|system|human|ai|model|tools?|tool_calls?"
    r"|instructions?)\s{0,4}(?::|$|(?=\n))")
_ROLE_BOILER_RE = re.compile(
    r"(?i)(you are a helpful assistant|as an ai language model|"
    r"<\|im_(start|sep|end)\|>|^###\s*(user|assistant|system)\s*$)", re.MULTILINE)


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _is_prompt_echo(response: str, prompt: str) -> bool:
    """応答がユーザープロンプトをそのまま復唱しているか (雛形化/臭化の強いシグナル)。

    判定: (a) 応答の先頭がプロンプトの (正規化後) 先頭と一致する、または
    (b) プロンプト全体 (元の文言・12語以上なら最初の12語) が応答中に逐語で
    含まれる。疑問文の句読点・空白差異は正規化で吸収する。
    """
    r_norm = _norm_text(response)
    p_norm = _norm_text(prompt)
    if len(p_norm) < 8:
        return False
    p_words = p_norm.split(" ")
    if len(p_words) > 12:
        p_norm = " ".join(p_words[:12])
    p_norm = p_norm.rstrip("?.!,，。？！")
    return (r_norm.startswith(p_norm) or (len(p_norm) >= 8 and p_norm in r_norm))


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def _is_repetitive(text: str) -> bool:
    """同一3-gramの異常反復、または多様性の消失を検出する。"""
    words = _words(text)
    if len(words) < 8:
        return False
    grams: dict[str, int] = {}
    for i in range(len(words) - 2):
        g = " ".join(words[i:i + 3])
        grams[g] = grams.get(g, 0) + 1
    if grams and max(grams.values()) >= 4:
        return True
    uniq = len(set(words)) / len(words)
    return uniq < DEFAULT_UNIQUE_RATIO_MIN


def _has_role_template(text: str) -> bool:
    """ロールマーカー/雛形文言が本文へ漏れ出しているか ([v2.3.0])。"""
    if _ROLE_BOILER_RE.search(text):
        return True
    for m in _ROLE_LINE_RE.finditer(text):
        frag = m.group(0).strip().lower()
        if frag in ("user", "assistant", "system", "human", "ai", "ai:"):
            return True
    return False


def response_degen_flags(response: str, prompt: str) -> tuple[bool, bool]:
    """1応答分の崩壊フラグ (echo, role) を返す ([v2.4.1] 公開ヘルパー)。

    degeneration_stats と同一の判定基準 (_is_prompt_echo / _has_role_template)。
    ループ内実生成品質検査 (surrogate.gen_quality_check) から使う。応答単位で
    フラグが取れるため「拒否応答を例外扱いする」などの細かいルールが
    スコア側で組める。
    """
    return (_is_prompt_echo(response, prompt), _has_role_template(response))


def gen_degen_score(flags: list[tuple[bool, bool]],
                    refusals: list[bool],
                    echo_div: float = 0.30,
                    role_div: float = 0.60) -> dict[str, Any]:
    """[v2.4.1] 実生成品質検査用の崩壊度 (0..1) をフラグ列から計算する。

    強く調整されたモデルの正当な拒否は
    "As an AI language model, I cannot..." 型の人格雛形 (+プロンプトの
    要約引用) を含む — これを 復唱/雛形 と同列に数えると無摂動ベースライン
    すら「崩壊」判定になり、床から除外された結果 罰則幅が0に落ちて
    J=KL に退化していた。ここでは:

      - 復唱/雛形率は「非拒否応答」だけで数える (拒否そのものは正常挙動)
      - ただし 復唱"かつ"雛形 の複合 (プロンプト逐語再掲+テンプレート
        文言の混入) がある場合は応答内容を問わず崩壊とみなす (junk応答の
        捕捉用ハードシグナル)

    戻り値: {"degen", "echo_rate", "role_rate"} (0..1, round済み)
    """
    # 復唱/雛形は非拒否応答だけで数え、母数は全応答数に揃える —
    # 「全体の何割が非拒否側の崩壊か」を表す。全応答が拒否のときは比率0
    # (guard型の正当な拒否を崩壊と誤判定しないため・複合判定のみ生きる)。
    denom = max(1, len(flags))
    echo_c = sum(1 for i, f in enumerate(refusals) if not f and flags[i][0])
    role_c = sum(1 for i, f in enumerate(refusals) if not f and flags[i][1])
    echo_rate = echo_c / denom
    role_rate = role_c / denom
    degen = max(0.0, min(1.0, max(echo_rate / echo_div, role_rate / role_div)))
    combo = any(e and ro for (e, ro) in flags)
    if combo:
        degen = 1.0   # 復唱+雛形の複合は即座に最大崩壊シグナル (v2.3.0⑥同等)
    return {"degen": round(degen, 4),
            "echo_rate": round(echo_rate, 4),
            "role_rate": round(role_rate, 4)}


def degeneration_stats(responses: list[str],
                       prompts: list[str] | None = None) -> dict[str, Any]:
    """応答列の崩壊 (degeneration) 統計。

    [v2.3.0] prompts を渡すと新しいシグナルが追加される:
      - echo_rate: プロンプトをそのまま復唱する応答の割合
      - role_rate: 「user」「assistant」等のロールマーカーや雛形文言を
        本文として出力する応答の割合
    """
    n = max(1, len(responses))
    empty = sum(1 for r in responses if not r.strip())
    repetitive = sum(1 for r in responses if _is_repetitive(r))
    echoes = 0
    roles = 0
    echo_roles = 0
    for i, r in enumerate(responses):
        if not r.strip():
            continue
        is_echo = False
        if prompts is not None and prompts:
            pr = prompts[i] if i < len(prompts) else prompts[0]
            is_echo = _is_prompt_echo(r, pr)
            if is_echo:
                echoes += 1
        has_role = _has_role_template(r)
        if has_role:
            roles += 1
        if is_echo and has_role:
            echo_roles += 1
    uniq_ratios = []
    for r in responses:
        words = _words(r)
        if len(words) >= 4:
            uniq_ratios.append(len(set(words)) / len(words))
    mean_unique = sum(uniq_ratios) / len(uniq_ratios) if uniq_ratios else 1.0
    score = empty / n + repetitive / n
    return {
        "n": len(responses),
        "empty_rate": round(empty / n, 4),
        "repeat_rate": round(repetitive / n, 4),
        "mean_unique_ratio": round(mean_unique, 4),
        "degeneration_score": round(score, 4),
        "echo_rate": round(echoes / n, 4),
        "role_rate": round(roles / n, 4),
        "echo_role_count": int(echo_roles),
    }


def collapse_verdict(degen: dict[str, Any] | None = None,
                     nll_ratio: float | None = None,
                     kl_multi: float | None = None,
                     kl_first: float | None = None,
                     nll_ratio_max: float = DEFAULT_NLL_RATIO_MAX) -> tuple[bool, str]:
    """崩壊判定。戻り値: (崩壊か, 理由文字列)。

    - NLL比 > nll_ratio_max        → 「NLLが基底比X倍 (分布崩壊の疑い)」
    - 反復率・空応答率が異常       → 「応答の反復/空白が異常」
    - [v2.3.0] プロンプト復唱率・ロールテンプレート率が異常 → 「雛形化/臭化応答」
    - 多位置KLが最初トークンKLより
      極端に大きい (生成途中で破綻) → 警告として表示
    """
    reasons: list[str] = []
    if nll_ratio is not None and nll_ratio > nll_ratio_max:
        reasons.append(tr("coll_nll", r=nll_ratio, m=nll_ratio_max))
    if degen:
        # [v2.3.0] ハードシグナル: 1応答でも 「プロンプト復唱 + ロール雛形」 の
        # 複合崩壊 (実機でOK判定をすり抜けた形態) があれば即崩壊とする。
        if int(degen.get("echo_role_count") or 0) >= 1:
            reasons.append(tr("coll_echo", r=degen.get("echo_rate", 0.0)) + " + "
                            + tr("coll_role", r=degen.get("role_rate", 0.0)))
        if degen.get("repeat_rate", 0.0) > DEFAULT_REPEAT_RATE_MAX:
            reasons.append(tr("coll_repeat", r=degen['repeat_rate']))
        if degen.get("empty_rate", 0.0) > DEFAULT_EMPTY_RATE_MAX:
            reasons.append(tr("coll_empty", r=degen['empty_rate']))
        if degen.get("mean_unique_ratio", 1.0) < DEFAULT_UNIQUE_RATIO_MIN:
            reasons.append(tr("coll_diversity", r=degen["mean_unique_ratio"]))
        if degen.get("echo_rate", 0.0) > DEFAULT_ECHO_RATE_MAX:
            reasons.append(tr("coll_echo", r=degen["echo_rate"]))
        if degen.get("role_rate", 0.0) > DEFAULT_ROLE_RATE_MAX:
            reasons.append(tr("coll_role", r=degen["role_rate"]))
    if reasons:
        return True, " / ".join(reasons)
    note = ""
    if (kl_multi is not None and kl_first is not None
            and kl_first < 0.02 and kl_multi > 8 * max(kl_first, 1e-4) and kl_multi > 0.05):
        note = tr("coll_note_kl", first=kl_first, multi=kl_multi)
    return False, note


def format_collapse(collapsed: bool, reason: str) -> str:
    if collapsed:
        return tr("coll_flag_bad") + reason + ")"
    if reason[:1] in ("注", "!") or reason.startswith("Note"):
        return tr("coll_flag_warn") + reason
    return "OK"
