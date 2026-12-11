# -*- coding: utf-8 -*-
"""階層オフロード (v1.6.0新設 / v1.6.1即時配置): VRAM → DRAM → SSD の3層重み配置。

Google Colab T4 (VRAM 16GB / DRAM 12GB・スワップなし) のような
「GPUはあるがメモリ総量がモデルより小さい」環境で、CUDA OOM や
OOM-kill で実行が停止しないようにするための機能群。

3層の概念:
  Tier 0 (VRAM) : 計算デバイス上の重み (従来どおり。最速)
  Tier 1 (DRAM) : CPU RAM上の重み。forward時に必要な行ブロックだけ
                  計算デバイスへ転送して計算する (ストリーミングGEMM)
  Tier 2 (SSD)  : スクラッチファイル上の重み (numpy.memmap)。
                  DRAMにも載りきらない分をSSDへ置く。読み込みは
                  ページ単位で行われ、OSのページキャッシュが自動的に
                  「使える分だけDRAMに載せる」キャッシュとして働く
                  (Colabはスワップがないため、この層が実質的な
                  「仮想メモリ」の代替になる)

構成:
  1. DiskStore / DiskTensorRef  … SSD上のテンソル (生バイト列 + メタ情報)
  2. OffloadLinear / OffloadEmbedding … Tier 1/2 に置かれた重みを持つ
     nn.Linear / nn.Embedding 互換モジュール (行チャンクGEMM)
  3. OffloadManager … ロード後の重みを3層へ配置するプランナー +
     実行中のCUDA OOM対応 (VRAMの重みを一段下げるデモーション)
     [v1.6.1] ストリーミング読み込み中の即時配置 (place_int4_now /
     place_arrived): 重みは到着・INT4化した時点で順次 VRAM → DRAM → SSD
     へ積まれる。モデル全体をRAMへ保持する期間はなくなるため、
     DRAM 12GB・スワップなし (Colab T4) 環境で大規模MoEの読み込みが
     途中で停止していた v1.6.0 の問題を解消する。

設計上の注意:
  - すべてのオフロードモジュールは ``weight`` 属性に meta テンソルを
    返す (リモートコードの ``hidden.to(module.weight.dtype)`` 参照対策。
    PackedInt4Linear と同じ方式)。実体は ``tqa_real_weight()`` で取得する。
  - オフロードモジュールの重みは nn.Parameter / register_buffer に
    登録しない (``model.to(device)`` が勝手にVRAMへ引き上げてしまうのを
    防ぐため)。
  - CPU実行では Tier 0 = DRAM そのものであるため、DRAMに載る重みは
    従来のネイティブモジュールのままラップしない (速度を落とさない)。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .msg import tr


def _safe_print(text: str) -> None:
    """ui.LINES (進捗live行) と衝突しないprint (循環import回避の遅延import)。"""
    try:
        from .ui import print_line
        print_line(text)
    except Exception:
        try:
            print(text, flush=True)
        except Exception:
            pass


def is_cuda_oom(e: BaseException) -> bool:
    """CUDA OOM (torch.cuda.OutOfMemoryError / "out of memory" RuntimeError)。"""
    if isinstance(e, MemoryError):
        return True
    try:
        if isinstance(e, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    if isinstance(e, RuntimeError) and "out of memory" in str(e).lower():
        return True
    return False


def cuda_empty_cache() -> None:
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ================================================================ SSD層: テンソル格納


class DiskTensorRef:
    """SSD上に置かれた1テンソルへの参照。

    ファイルは「テンソルの生バイト列 (row-major連続)」。numpy.memmap で
    マップし、torch.from_numpy でビューを作る。dtype は uint8 でマップ
    してから ``.view(dtype)`` で解釈するため、numpy に存在しない
    bfloat16 でも扱える。

    読み取りはページキャッシュ経由 (カーネルが自動管理)。プロセスの
    匿名メモリ (cgroupのOOM-kill対象) は増やさない。

    注意: ``read_rows`` / ``read_all`` が返すテンソルはマッピングの
    「ビュー」であり読み取り専用として扱うこと (in-place書き込みは
    read-onlyマッピングのためSEGVする)。本モジュール内の全call siteは
    読み取りのみ (bitwise演算・F.linear はすべて新テンソルを生成する)。
    """

    __slots__ = ("path", "shape", "dtype", "_nbytes", "_mm", "_view")

    def __init__(self, path: Path, shape: tuple[int, ...], dtype: torch.dtype):
        self.path = Path(path)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        n = 1
        for s in self.shape:
            n *= s
        self._nbytes = n * torch.empty((), dtype=dtype).element_size()
        self._mm = None
        self._view: torch.Tensor | None = None

    # ------------------------------------------------------------ 読み取り

    def _ensure_view(self) -> torch.Tensor:
        if self._view is None:
            import warnings
            import numpy as np
            if not self.path.exists():
                raise FileNotFoundError(f"offload tensor missing: {self.path}")
            mm = np.memmap(self.path, dtype=np.uint8, mode="r",
                           shape=(self._nbytes,))
            # 読み取り専用ビュー (本モジュールの全call siteは読み取りのみ。
            # 書き込み不可の警告は意図された動作のため抑制する)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                t = torch.from_numpy(mm)
            if self.dtype != torch.uint8:
                t = t.view(self.dtype)
            if tuple(t.shape) != self.shape:
                t = t.view(self.shape)
            self._mm = mm
            self._view = t
        return self._view

    def read_all(self) -> torch.Tensor:
        """テンソル全体のビュー (読み取り専用・ページ遅延読み込み)。"""
        return self._ensure_view()

    def read_rows(self, r0: int, r1: int) -> torch.Tensor:
        """先頭次元の行範囲 [r0, r1) のビュー (読み取り専用)。"""
        return self._ensure_view()[r0:r1]

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def rewrite(self, t: torch.Tensor) -> None:
        """同じパスへテンソルを書き戻す (exactモード摂動の適用・復元用)。"""
        flat = t.detach().contiguous().reshape(-1)
        if flat.dtype != torch.uint8:
            flat = flat.view(torch.uint8)
        import numpy as np
        arr = flat.numpy()
        mm_w = np.memmap(self.path, dtype=arr.dtype, mode="r+",
                         shape=(self._nbytes,))
        mm_w[:] = arr
        mm_w.flush()
        del mm_w
        self._view = None   # ビューを作り直させる


class DiskStore:
    """SSD層のスクラッチディレクトリ管理。

    ``<scratch>/<name>.tq`` にテンソルの生バイト列を書き出す。
    既定のスクラッチ位置は ``<cache>/offload/`` (Colabでは
    ``--offload-scratch /content/...`` 等で変更可能)。
    """

    def __init__(self, root: Path, reset: bool = True):
        self.root = Path(root)
        if reset and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self._n = 0
        self.written_bytes = 0

    def write_tensor(self, t: torch.Tensor, name: str | None = None) -> DiskTensorRef:
        """CPUテンソルをファイルへ書き出し、参照を返す (tは変更しない)。"""
        self._n += 1
        fname = name or f"t{self._n:05d}.tq"
        path = self.root / fname
        flat = t.detach().contiguous().reshape(-1)
        if flat.dtype != torch.uint8:
            flat = flat.view(torch.uint8)
        import numpy as np
        arr = flat.numpy()
        mm_w = np.memmap(path, dtype=arr.dtype, mode="w+",
                         shape=(arr.shape[0],))
        mm_w[:] = arr
        mm_w.flush()
        del mm_w
        self.written_bytes += int(arr.nbytes)
        return DiskTensorRef(path, t.shape, t.dtype)

    def cleanup(self) -> None:
        """スクラッチを消去する (任意呼び出し用。ファイルはcache配下)。"""
        shutil.rmtree(self.root, ignore_errors=True)


# ================================================================ Tier 1/2 モジュール


class OffloadLinear(nn.Module):
    """重みがDRAM/SSDにある nn.Linear 互換モジュール (行チャンクGEMM)。

    - home="cpu" : 重みテンソルをCPU RAMに保持 (Tier 1)
    - home="disk": 重みを DiskTensorRef (SSD) に保持 (Tier 2)
    - home="gpu" : ``tqa_to_device`` で重みを計算デバイスへ昇格した状態
      (Tier 0。行チャンク計算は同一デバイス内で行われるため通常の
      nn.Linear と同一のカーネルになる)

    forwardは出力次元を行ブロック (既定 ~16MB) ごとに分割して計算する:
    各ブロックの重みだけを計算デバイスへ転送し部分行列積を書き込む。
    これにより計算デバイス側の使用量は行ブロック1つ分で一定になる。

    ``weight`` 属性は meta テンソル (形状/dtype参照用)。実体は
    ``tqa_real_weight()`` / ``tqa_set_weight()`` で扱う。
    """

    def __init__(self, weight: torch.Tensor | DiskTensorRef,
                 bias: torch.Tensor | None = None,
                 chunk_bytes: int = 16 * 1024 * 1024):
        super().__init__()
        self._home = "disk" if isinstance(weight, DiskTensorRef) else "cpu"
        self._w: torch.Tensor | DiskTensorRef = weight
        self._b = bias.detach().clone() if bias is not None else None
        shape = weight.shape
        dtype = weight.dtype
        self.out_features = int(shape[0])
        self.in_features = int(shape[1])
        self._weight_dtype = dtype
        self._chunk_bytes = int(chunk_bytes)
        self.__dict__["_weight_meta"] = None

    # ------------------------------------------------------------ 互換属性

    @property
    def weight(self) -> torch.Tensor:
        w = self.__dict__.get("_weight_meta")
        if w is None:
            w = torch.empty((self.out_features, self.in_features),
                            dtype=self._weight_dtype, device="meta")
            self.__dict__["_weight_meta"] = w
        return w

    @property
    def bias(self) -> torch.Tensor | None:
        return self._b

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self._b is not None}, home={self._home}")

    # ------------------------------------------------------------ 実体アクセス

    def tqa_home(self) -> str:
        return self._home

    def tqa_weight_bytes(self) -> int:
        if isinstance(self._w, DiskTensorRef):
            return self._w.nbytes
        return self._w.numel() * self._w.element_size()

    def tqa_param_count(self) -> int:
        return self.out_features * self.in_features

    def tqa_real_weight(self) -> torch.Tensor:
        """完全な重みを返す (読み取り専用。エンジンのスペック計算用)。

        cpu home: バッキングテンソルそのもの / disk home: mmapビュー。
        書き込みが必要な呼び出し側 (exactモード) は .clone() してから
        使い、tqa_set_weight で書き戻すこと。
        """
        if isinstance(self._w, DiskTensorRef):
            return self._w.read_all()
        return self._w

    def tqa_set_weight(self, new_w: torch.Tensor) -> None:
        """重みを書き換える (exactモードの摂動適用・復元用)。"""
        if tuple(new_w.shape) != (self.out_features, self.in_features):
            raise ValueError("shape mismatch in tqa_set_weight")
        if isinstance(self._w, DiskTensorRef):
            self._w.rewrite(new_w)
        else:
            self._w = new_w.detach().clone()
            self._weight_dtype = new_w.dtype

    # ------------------------------------------------------------ home移動

    def tqa_to_disk(self, store: DiskStore) -> None:
        if self._home == "disk":
            return
        if self._home == "gpu":
            self._w = self._w.cpu()
        self._w = store.write_tensor(self._w)
        self._home = "disk"

    def tqa_to_cpu(self) -> None:
        """一段下げる (gpu → cpu / disk → cpu)。"""
        if self._home == "cpu":
            return
        if self._home == "gpu":
            self._w = self._w.cpu()
        else:
            self._w = self._w.read_all().clone()
        self._home = "cpu"

    def tqa_to_device(self, device: str) -> bool:
        """重みを計算デバイスへ昇格 (cpu → gpu)。OOM時は False。"""
        if self._home == "cpu":
            try:
                self._w = self._w.to(device)
                if self._b is not None:
                    self._b = self._b.to(device)   # [v162] biasも一緒に
                self._home = "gpu"
                return True
            except Exception as e:  # noqa: BLE001
                if is_cuda_oom(e):
                    cuda_empty_cache()
                    return False
                raise
        return False

    # ------------------------------------------------------------ forward

    def _rows(self, r0: int, r1: int) -> torch.Tensor:
        if isinstance(self._w, DiskTensorRef):
            return self._w.read_rows(r0, r1)
        return self._w[r0:r1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        y = x.new_empty(*x.shape[:-1], self.out_features)
        esize = torch.empty((), dtype=self._weight_dtype).element_size()
        row_bytes = max(1, self.in_features * esize)
        rows = max(1, self._chunk_bytes // row_bytes)
        for r0 in range(0, self.out_features, rows):
            r1 = min(self.out_features, r0 + rows)
            w = self._rows(r0, r1)
            if w.device != dev:
                w = w.to(dev)
            y[..., r0:r1] = F.linear(x, w)
        if self._b is not None:
            b = self._b
            if b.device != dev or b.dtype != x.dtype:
                b = b.to(dev, x.dtype)
            y = y + b
        return y


class OffloadEmbedding(nn.Module):
    """重みがDRAM/SSDにある nn.Embedding 互換モジュール。

    埋め込み参照は「行 (=トークン) 単位のランダムアクセス」であり
    行チャンク分割ができないため、forwardごとに重み全体を使う
    (disk homeではページキャッシュ経由の遅延読み込み)。埋め込みは
    attn/mlpより小さいため通常はTier 0/1に収まる想定で、
    disk homeは最後の逃げ道。
    """

    def __init__(self, weight: torch.Tensor | DiskTensorRef):
        super().__init__()
        self._home = "disk" if isinstance(weight, DiskTensorRef) else "cpu"
        self._w = weight
        shape = weight.shape
        dtype = weight.dtype
        self.num_embeddings = int(shape[0])
        self.embedding_dim = int(shape[1])
        self._weight_dtype = dtype
        self.padding_idx = None
        self.__dict__["_weight_meta"] = None

    @property
    def weight(self) -> torch.Tensor:
        w = self.__dict__.get("_weight_meta")
        if w is None:
            w = torch.empty((self.num_embeddings, self.embedding_dim),
                            dtype=self._weight_dtype, device="meta")
            self.__dict__["_weight_meta"] = w
        return w

    def tqa_home(self) -> str:
        return self._home

    def tqa_weight_bytes(self) -> int:
        if isinstance(self._w, DiskTensorRef):
            return self._w.nbytes
        return self._w.numel() * self._w.element_size()

    def tqa_param_count(self) -> int:
        return self.num_embeddings * self.embedding_dim

    def tqa_real_weight(self) -> torch.Tensor:
        """完全な重みを返す (読み取り専用ビュー)。"""
        if isinstance(self._w, DiskTensorRef):
            return self._w.read_all()
        return self._w

    def tqa_to_disk(self, store: DiskStore) -> None:
        if self._home == "disk":
            return
        self._w = store.write_tensor(self._w)
        self._home = "disk"

    def tqa_to_cpu(self) -> None:
        if self._home == "cpu":
            return
        self._w = self._w.read_all().clone()
        self._home = "cpu"

    def tqa_to_device(self, device: str) -> bool:
        if self._home == "cpu":
            try:
                self._w = self._w.to(device)
                self._home = "gpu"
                return True
            except Exception as e:  # noqa: BLE001
                if is_cuda_oom(e):
                    cuda_empty_cache()
                    return False
                raise
        return False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        dev = input_ids.device
        w = (self._w if isinstance(self._w, torch.Tensor)
             else self._w.read_all())
        if w.device != dev:
            # 検索は重みと同じデバイス (CPU) で行い、結果だけ転送する
            ids = input_ids.cpu() if input_ids.device.type != "cpu" else input_ids
            return F.embedding(ids, w).to(dev)
        return F.embedding(input_ids, w)


# ================================================================ 配置プランナー


@dataclass
class OffloadStats:
    """配置結果の集計 (表示・run_summary記録用)。"""
    device: str = "cpu"
    vram_budget_gb: float = 0.0
    dram_budget_gb: float = 0.0
    vram_weights_gb: float = 0.0     # Tier 0 に置いた重み
    dram_weights_gb: float = 0.0     # Tier 1
    ssd_weights_gb: float = 0.0      # Tier 2
    n_modules_vram: int = 0
    n_modules_dram: int = 0
    n_modules_ssd: int = 0
    scratch_dir: str = ""
    demotions_runtime: int = 0       # 実行中のOOMデモーション回数
    incremental: bool = False        # [v161] 読み込み中の即時配置を使用したか

    def describe(self) -> list[str]:
        return [
            tr("offload_stats_line1",
               v=self.vram_weights_gb, d=self.dram_weights_gb,
               s=self.ssd_weights_gb),
            tr("offload_stats_line2",
               a=self.n_modules_vram, b=self.n_modules_dram,
               c=self.n_modules_ssd, dir=self.scratch_dir),
        ]

    def as_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "vram_budget_gb": round(self.vram_budget_gb, 2),
            "dram_budget_gb": round(self.dram_budget_gb, 2),
            "weights_gb": {"vram": round(self.vram_weights_gb, 2),
                           "dram": round(self.dram_weights_gb, 2),
                           "ssd": round(self.ssd_weights_gb, 2)},
            "modules": {"vram": self.n_modules_vram, "dram": self.n_modules_dram,
                        "ssd": self.n_modules_ssd},
            "scratch_dir": self.scratch_dir,
            "runtime_demotions": self.demotions_runtime,
            "incremental": self.incremental,
        }


class OffloadManager:
    """モデル重みの3層配置と実行中OOM対応。

    使い方 (cli.py):
      1. ロード時は load_device="cpu" でストリーミング読み込み
         (全重みを一度CPUに置く。GPU直接ロードはOOMリスクがあるため)
      2. place(model, registry) で予算に従い3層へ配置
      3. OOMハンドラ (handle_oom) を guard / evaluator へ接続

    予算:
      - VRAM: 空きVRAM × 0.85 − 予備 (活性・logits・脱量子化キャッシュ分。
        大語彙モデルはlogitsがGB級になるため 総VRAMの15% + 2.5GB を控除)
      - DRAM: 空きRAM × 0.60 (Python本体・境界キャッシュ・ページキャッシュ
        の余白)。Colabのスワップなし環境では、この予算を超えた分が
        SSD層 (Tier 2) に置かれ、OOM-kill の代わりにディスク読み取りになる

    配置方針 (cuda実行):
      1. 小さいパラメータ/バッファ (norm等) → VRAM
      2. 埋め込み (毎forward必須) → VRAM → 無理ならDRAM → SSD
      3. 摂動対象bf16 Linear + lm_head (キャッシュ機構が無い・毎forward)
         → VRAM → 無理ならDRAM (OffloadLinear) → SSD
      4. INT4モジュール (脱量子化キャッシュで実質bf16速度になり得る)
         → VRAM → DRAM → SSD
    CPU実行では Tier 0 = DRAM であるため、DRAMに載る重みはネイティブ
    モジュールのままラップしない (高速経路を維持)。
    """

    def __init__(self, device: str, scratch_dir: Path | None,
                 allow_disk: bool = True,
                 vram_budget_gb: float | None = None,
                 dram_budget_gb: float | None = None,
                 quiet: bool = False):
        from .memguard import ram_available_gb, vram_free_gb
        self.device = device
        self.is_cuda = device.startswith("cuda")
        self.allow_disk = allow_disk
        self.quiet = quiet
        self.store: DiskStore | None = None
        if scratch_dir is not None:
            self.store = DiskStore(scratch_dir, reset=True)
        if vram_budget_gb is None:
            vfree, vtotal = (vram_free_gb(device) if self.is_cuda else (0.0, 0.0))
            reserve = 2.5 + 0.15 * vtotal
            vram_budget_gb = max(0.0, vfree * 0.85 - reserve)
        if dram_budget_gb is None:
            dram_budget_gb = max(0.5, ram_available_gb() * 0.60)
        self.vram_budget = int(vram_budget_gb * (1024 ** 3))
        self.dram_budget = int(dram_budget_gb * (1024 ** 3))
        self.stats = OffloadStats(device=device,
                                  vram_budget_gb=vram_budget_gb,
                                  dram_budget_gb=dram_budget_gb,
                                  scratch_dir=(str(scratch_dir)
                                               if scratch_dir else ""))
        # 実行中OOM対応の管理対象
        self._gpu_int4: list[Any] = []       # VRAM上のINT4モジュール (降格候補)
        # [v161] 読み込み中の即時配置 (place_int4_now / place_arrived) が
        # 処理済みのモジュール。最終 place() が二重配置・二重計上しない
        # ための台帳。
        self._placed: set[int] = set()
        self._placed_small: set[int] = set()   # 小テンソルの計算デバイス移動済み

    # ------------------------------------------------------------ ユーティリティ

    def _say(self, msg: str) -> None:
        if not self.quiet:
            _safe_print(msg)

    @staticmethod
    def _fix_registry(registry, id_map: dict[int, nn.Module]) -> None:
        """registry内のTargetModule.module参照をラップ後モジュールへ差し替える。"""
        if not id_map:
            return
        for comp in registry.components:
            for _li, tms in registry.map[comp].items():
                for tm in tms:
                    new = id_map.get(id(tm.module))
                    if new is not None:
                        tm.module = new

    def _disk_allowed(self) -> bool:
        return self.allow_disk and self.store is not None

    # ------------------------------------------------------------ 配置

    def place(self, model: nn.Module, registry) -> OffloadStats:
        """ロード済みモデル (load_device=cpu) の重みを3層へ配置する。

        前提: model の重みはすべてCPUにある (ストリーミングロードの
        load_device="cpu" または load_model(device="cpu"))。
        """
        from .quant4 import PackedInt4Embedding, PackedInt4FusedExperts, PackedInt4Linear

        # ---- 0. モジュールの収集と順序 (named_modules順 = レイヤ順) ----
        order: dict[int, int] = {}
        path_of: dict[int, str] = {}
        int4_mods: list[Any] = []
        embeddings: list[nn.Embedding] = []
        for i, (path, mod) in enumerate(model.named_modules()):
            order[id(mod)] = i
            path_of[id(mod)] = path
            # [v4.1] PackedInt4Embedding (巨大埋め込みのINT4化) はINT4モジュール
            # と同じ3層配置 (VRAM→DRAM→SSD) で扱う (参照行のみの復号のため
            # キャッシュ機構は不要)
            if isinstance(mod, (PackedInt4Linear, PackedInt4FusedExperts,
                                PackedInt4Embedding)):
                int4_mods.append(mod)
            elif isinstance(mod, nn.Embedding):
                embeddings.append(mod)
        int4_mods.sort(key=lambda m: order.get(id(m), 1 << 30))

        top = model.get_base_model() if hasattr(model, "get_base_model") else model
        lm = getattr(top, "lm_head", None)

        # 重み共有 (tie) の検出: lm_head.weight is embedding.weight
        tied_emb_weight = None
        if lm is not None:
            for emb in embeddings:
                if getattr(lm, "weight", None) is getattr(emb, "weight", None):
                    tied_emb_weight = emb.weight
                    break

        # ---- 1. 小さいパラメータ/バッファ (norm・inv_freq等) を計算デバイスへ ----
        #    (埋め込み・対象Linear・INT4モジュールの重みは下の個別処理)
        if self.is_cuda:
            skip_ids: set[int] = set()
            for mod in int4_mods:
                for _pn, p in mod.named_parameters(recurse=False):
                    skip_ids.add(id(p))
                for _pn, b in mod.named_buffers(recurse=False):
                    skip_ids.add(id(b))
            for emb in embeddings:
                for _pn, p in emb.named_parameters(recurse=False):
                    skip_ids.add(id(p))
            if lm is not None:
                for _pn, p in lm.named_parameters(recurse=False):
                    skip_ids.add(id(p))
                for _pn, b in lm.named_buffers(recurse=False):
                    skip_ids.add(id(b))
            for comp in registry.components:
                for _li, tms in registry.map[comp].items():
                    for tm in tms:
                        m = tm.module
                        for _pn, p in m.named_parameters(recurse=False):
                            skip_ids.add(id(p))
                        for _pn, b in m.named_buffers(recurse=False):
                            skip_ids.add(id(b))
            moved = 0
            for _name, p in list(model.named_parameters()) + list(model.named_buffers()):
                if p.is_meta or p.device.type != "cpu" or id(p) in skip_ids:
                    continue
                if p.numel() * p.element_size() > 256 * 1024 * 1024:
                    continue   # 大きいものは下の個別処理で扱う
                try:
                    p.data = p.data.to(self.device)
                    moved += 1
                except Exception as e:  # noqa: BLE001
                    if is_cuda_oom(e):
                        cuda_empty_cache()
                        break
                    raise
            if moved:
                self._say(tr("offload_small_moved", n=moved))

        # ---- 2. 埋め込み (毎forward必須。優先的にTier 0へ) ----
        for emb in embeddings:
            if id(emb) in self._placed:   # [v161] 読み込み中に配置済み
                continue
            self._place_embedding(model, emb, path_of[id(emb)],
                                  tied_emb_weight, lm)

        # ---- 3. 摂動対象bf16 Linear (レイヤ順) + lm_head (非tie) ----
        #    キャッシュ機構を持たない (毎forwardで必要) ためINT4より優先。
        target_linears: list[nn.Linear] = []
        seen: set[int] = set()
        if lm is not None and isinstance(lm, nn.Linear) \
                and getattr(lm, "weight", None) is not tied_emb_weight \
                and id(lm) not in self._placed:      # [v161]
            target_linears.append(lm)
            seen.add(id(lm))
        for comp in registry.components:
            for li in sorted(registry.map[comp].keys()):
                for tm in registry.map[comp][li]:
                    m = tm.module
                    if tm.fused or not isinstance(m, nn.Linear):
                        continue   # 融合3D専門家はステップ3bで処理
                    if id(m) in self._placed:        # [v161] 読み込み中に配置済み
                        continue
                    if id(m) not in seen:
                        seen.add(id(m))
                        target_linears.append(m)
        target_linears.sort(key=lambda m: order.get(id(m), 1 << 30))
        for lin in target_linears:
            self._place_linear(model, registry, lin, path_of.get(id(lin)))

        # ---- 3b. 融合3D専門家の摂動対象 (bf16 3D Parameter) ----
        #    ストリーミング不可 (単一デバイスに載る必要がある)。VRAMに載らな
        #    い場合はロード時の自動調整 (INT4化+除外) で対処済みのはずだが、
        #    ここでも残っていたら明確なエラーで案内する。
        for comp in registry.components:
            for li in sorted(registry.map[comp].keys()):
                for tm in registry.map[comp][li]:
                    if not tm.fused:
                        continue
                    if id(tm.module) in self._placed:   # [v161]
                        continue
                    self._place_fused(model, tm)

        # ---- 4. INT4モジュール (レイヤ順。脱量子化キャッシュで弾性) ----
        for mod in int4_mods:
            if id(mod) in self._placed:   # [v161] 読み込み中に配置済み
                continue
            nbytes = mod.memory_bytes()
            if self.is_cuda and nbytes <= self.vram_budget:
                try:
                    if mod.tqa_to_device(self.device):
                        self._gpu_int4.append(mod)
                        self.vram_budget -= nbytes
                        self.stats.vram_weights_gb += nbytes / (1024 ** 3)
                        self.stats.n_modules_vram += 1
                        continue
                except Exception as e:  # noqa: BLE001
                    if not is_cuda_oom(e):
                        raise
                    cuda_empty_cache()
                    self.vram_budget = max(0, self.vram_budget - (1024 ** 3))
            # Tier 1 (DRAM) — cpuホーム (ロード済みの状態)
            if not self._disk_allowed() or nbytes <= self.dram_budget:
                if self._disk_allowed():
                    self.dram_budget -= nbytes
                self.stats.dram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_dram += 1
                continue
            # Tier 2 (SSD)
            mod.tqa_to_disk(self.store)
            self.stats.ssd_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_ssd += 1

        for line in self.stats.describe():
            self._say(line)
        # ---- 5. [v162] 残留デバイス監査 ----
        #    3層配置の対象外モジュール (アーキテクチャ固有の conv/gate等で
        #    サイズ閾値を超えていたもの) の重みがCPUに残っていると、
        #    計算デバイスでの forward が cuda:0 × cpu のデバイス不一致で
        #    失敗する。配置漏れがあればここで計算デバイスへ移動する。
        self._audit_residual(model)
        return self.stats

    def _audit_residual(self, model: nn.Module) -> None:
        """[v162] 配置後に計算デバイスへ載っていない重みが残っていないか監査する。

        3層配置の対象外モジュール (アーキテクチャ固有の conv/gate等) の
        重みがCPUに残っていると、計算デバイスでの forward が
        cuda:0 × cpu のデバイス不一致で失敗する。検出したら計算デバイスへ
        移動する (CUDA OOM時は handle_oom でVRAM重みを降格して再試行)。
        """
        stranded = self._find_stranded(model)
        if not stranded:
            return
        dev = torch.device(self.device)
        moved = 0
        for name, p in stranded:
            if not self._move_stranded(name, p, dev):
                raise RuntimeError(
                    tr("offload_residual_stuck", name=name))
            moved += 1
        if moved:
            self._say(tr("offload_residual_moved", n=moved))

    def _find_stranded(self, model: nn.Module) -> list[tuple[str, torch.Tensor]]:
        """[v162] 計算デバイス側にない実テンソル (移動候補) を検出する。

        監査対象: モデルツリー上の parameters/buffers のうち計算デバイス側
        にないもの。INT4モジュール (PackedInt4Linear / PackedInt4FusedExperts)
        のバッファは層管理 (DRAM/SSD層に置くのが正常動作) のため除外。
        Offload系ラッパはツリー上にパラメータを持たないため自動的に対象外。
        未ロード (meta) のテンソルも対象外。
        """
        dev = torch.device(self.device)
        if dev.type == "cpu":
            return []       # CPU実行では Tier 0 = DRAM のため移動不要
        from .quant4 import (PackedInt4Embedding, PackedInt4FusedExperts,
                             PackedInt4Linear)
        managed: set[int] = set()
        for _path, mod in model.named_modules():
            if mod is None:
                continue
            if isinstance(mod, (PackedInt4Linear, PackedInt4FusedExperts,
                                PackedInt4Embedding)):
                for _pn, p in mod.named_parameters(recurse=False):
                    if p is not None:
                        managed.add(id(p))
                for _pn, b in mod.named_buffers(recurse=False):
                    if b is not None:
                        managed.add(id(b))
        stranded: list[tuple[str, torch.Tensor]] = []
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if (p is None or p.is_meta or p.device.type == dev.type
                    or id(p) in managed):
                continue
            stranded.append((name, p))
        return stranded

    def _move_stranded(self, name: str, p: torch.Tensor,
                       dev: torch.device) -> bool:
        """[v162] 検出した重みを計算デバイスへ移動する (OOM時 False)。

        ``p.data =`` での移動は Parameter identity (tie_word_embeddings
        等の重み共有) を保つ。CUDA OOMした場合は handle_oom (VRAM重みの
        DRAM降格) で空きを作って一度だけ再試行する。
        """
        for attempt in range(2):
            try:
                p.data = p.data.to(dev)
                return True
            except Exception as e:  # noqa: BLE001
                if not is_cuda_oom(e):
                    raise
                cuda_empty_cache()
                if attempt == 0:
                    self.handle_oom()   # VRAM重みを降格して空きを作る
        return False

    # ------------------------------------------------------------ [v161] 読み込み中の即時配置

    def place_int4_now(self, mod) -> None:
        """[v161] INT4モジュールが1つ構築された時点で即座に3層へ配置する。

        v1.6.0は「モデル全体をRAMへ読み込んでから place() で一括配置」
        だったため、DRAM 12GB・スワップなしの環境 (Colab T4) では
        大規模MoE (ディスク67GB / INT4化後も約21GB) の読み込み途中に
        RAMが尽きて停止していた。v1.6.1ではINT4変換が済んだモジュールを
        構築直後に VRAM予算 → DRAM予算 → SSD の順で配置するため、
        RAMの保持量は処理中の1シャード分まで抑えられる。
        """
        if mod is None or id(mod) in self._placed:
            return
        self.stats.incremental = True
        try:
            nbytes = mod.memory_bytes()
        except Exception:
            return
        # Tier 0 (VRAM)
        if self.is_cuda and nbytes <= self.vram_budget:
            try:
                if mod.tqa_to_device(self.device):
                    self._gpu_int4.append(mod)
                    self.vram_budget -= nbytes
                    self.stats.vram_weights_gb += nbytes / (1024 ** 3)
                    self.stats.n_modules_vram += 1
                    self._placed.add(id(mod))
                    return
                # 昇格失敗 (OOM) → Tier 1へ
            except Exception as e:  # noqa: BLE001
                if not is_cuda_oom(e):
                    raise
                cuda_empty_cache()
                self.vram_budget = max(0, self.vram_budget - (1024 ** 3))
        # Tier 1 (DRAM)
        if (not self._disk_allowed()) or nbytes <= self.dram_budget:
            if self._disk_allowed():
                self.dram_budget -= nbytes
            self.stats.dram_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_dram += 1
            self._placed.add(id(mod))
            return
        # Tier 2 (SSD)
        try:
            mod.tqa_to_disk(self.store)
        except Exception:
            return   # 書き出し失敗: 未配置のまま (次のplace_arrivedで再試行)
        self.stats.ssd_weights_gb += nbytes / (1024 ** 3)
        self.stats.n_modules_ssd += 1
        self._placed.add(id(mod))

    def place_arrived(self, model: nn.Module, registry) -> None:
        """[v161] ストリーミング読み込みの進行中に到着済み重みを配置する
        (load_model_streamed がシャード読み込み完了ごとに呼ぶ)。

        ここで配置するもの (到着済み = metaでない実テンソルが入っているもの):
          1. 摂動対象bf16 Linear (lm_headを除く) … VRAM(ネイティブ) /
             超過時は OffloadLinear ラップ (DRAM/SSD)
          2. 埋め込み … VRAM/DRAMに載る場合のみネイティブ移動。
             載らない場合はここでは配置せず最終 place() に委ねる
             (tie_word_embeddings の解決はロード後の tie_weights() で
             行われるため、OffloadEmbedding へのラップは最終配置で行う)
          3. 小さなテンソル (norm/buffer等) … 計算デバイスへ (cuda時)
          4. INT4モジュール (構築時配置が済んでいない残り)

        最終 place() が処理するもの (ここでは触らない):
          - 埋め込み/lm_head のラップ (OffloadEmbedding/OffloadLinear) とSSD層
          - 融合3D専門家の摂動対象 (単一デバイス必須のため一括判定)
          - lm_head と埋め込みの tie (retie)
        """
        from .quant4 import (PackedInt4Embedding, PackedInt4FusedExperts,
                             PackedInt4Linear)

        self.stats.incremental = True
        top = model.get_base_model() if hasattr(model, "get_base_model") else model
        lm = getattr(top, "lm_head", None)

        # ---- 仕分け (named_modules順 = レイヤ順) ----
        path_of: dict[int, str] = {}
        int4_left: list[Any] = []
        emb_mods: list[nn.Embedding] = []
        fused_ids: set[int] = set()
        target_linears: list[nn.Linear] = []
        seen_t: set[int] = set()
        if registry is not None:
            for comp in registry.components:
                for li in sorted(registry.map.get(comp, {}).keys()):
                    for tm in registry.map.get(comp, {}).get(li, []):
                        m = tm.module
                        if m is None or id(m) in seen_t or id(m) in self._placed:
                            continue
                        seen_t.add(id(m))
                        if tm.fused:
                            fused_ids.add(id(m))
                            continue
                        if isinstance(m, nn.Linear):
                            target_linears.append(m)
        for path, mod in model.named_modules():
            if mod is None:
                continue
            path_of[id(mod)] = path
            if id(mod) in self._placed:
                continue
            # [v4.1] PackedInt4Embedding もINT4モジュールとして配置対象に
            if isinstance(mod, (PackedInt4Linear, PackedInt4FusedExperts,
                                PackedInt4Embedding)):
                int4_left.append(mod)
            elif isinstance(mod, nn.Embedding):
                emb_mods.append(mod)
        # lm_head は最終配置で扱う (sweepでは配置しない)

        # ---- 1) 摂動対象bf16 Linear (到着済みのものだけ) ----
        for lin in target_linears:
            w = getattr(lin, "weight", None)
            if not torch.is_tensor(w) or w.is_meta:
                continue                     # 未到着
            b = getattr(lin, "bias", None)
            if b is not None and (not torch.is_tensor(b) or b.is_meta):
                continue                     # bias未到着 → 次のシャードで
            self._place_linear_now(model, registry, lin, path_of.get(id(lin)))

        # ---- 2) 埋め込み (ネイティブ移動のみ。ラップは最終place()で) ----
        for emb in emb_mods:
            w = getattr(emb, "weight", None)
            if not torch.is_tensor(w) or w.is_meta:
                continue
            nbytes = w.numel() * w.element_size()
            if self.is_cuda and nbytes <= self.vram_budget:
                try:
                    emb.to(self.device)   # Parameter identityは維持 (tie安全)
                    self.vram_budget -= nbytes
                    self.stats.vram_weights_gb += nbytes / (1024 ** 3)
                    self.stats.n_modules_vram += 1
                    self._placed.add(id(emb))
                    continue
                except Exception as e:  # noqa: BLE001
                    if not is_cuda_oom(e):
                        raise
                    cuda_empty_cache()
                    self.vram_budget = max(0, self.vram_budget - (1024 ** 3))
            if not self.is_cuda and \
                    ((not self._disk_allowed()) or nbytes <= self.dram_budget):
                # cpu実行: ネイティブのまま Tier 1 (高速経路)
                if self._disk_allowed():
                    self.dram_budget -= nbytes
                self.stats.dram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_dram += 1
                self._placed.add(id(emb))
                continue
            # cuda実行でVRAM外 / 予算超過: 最終place()でラップ+tie処理

        # ---- 3) 小さなテンソル (norm/buffer等) を計算デバイスへ (cuda時) ----
        if self.is_cuda:
            hold: set[int] = set()   # ここでは動かしてはいけないもの
            for _path, mod in model.named_modules():
                if mod is None:
                    continue
                if (mod is lm) or (id(mod) in fused_ids):
                    for _pn, p in mod.named_parameters(recurse=False):
                        hold.add(id(p))
                    continue
                if isinstance(mod, (PackedInt4Linear, PackedInt4FusedExperts,
                                    PackedInt4Embedding)):
                    for _pn, p in mod.named_parameters(recurse=False):
                        hold.add(id(p))
                    for _pn, b in mod.named_buffers(recurse=False):
                        hold.add(id(b))
                elif isinstance(mod, nn.Embedding) and id(mod) not in self._placed:
                    # 配置見送り中の埋め込み (最終place()でラップするため)
                    for _pn, p in mod.named_parameters(recurse=False):
                        hold.add(id(p))
            moved = 0
            for _name, p in list(model.named_parameters()) + list(model.named_buffers()):
                if (p.is_meta or p.device.type != "cpu"
                        or id(p) in self._placed_small or id(p) in hold):
                    continue
                if p.numel() * p.element_size() > 256 * 1024 * 1024:
                    continue
                try:
                    p.data = p.data.to(self.device)
                    self._placed_small.add(id(p))
                    moved += 1
                except Exception as e:  # noqa: BLE001
                    if is_cuda_oom(e):
                        cuda_empty_cache()
                        break
                    raise
            if moved:
                self._say(tr("offload_small_moved", n=moved))

        # ---- 4) INT4モジュールの残り (構築時配置漏れ) ----
        for mod in int4_left:
            self.place_int4_now(mod)

    def _place_linear_now(self, model: nn.Module, registry, lin: nn.Linear,
                          path: str | None) -> None:
        """[v161] 到着済みの摂動対象Linearを配置する (sweep用)。

        place()._place_linear と同じ判断だが、_placed 台帳を更新する。
        """
        if path is None or not isinstance(lin, nn.Linear):
            return
        w = getattr(lin, "weight", None)
        if not torch.is_tensor(w) or w.is_meta:
            return
        nbytes = w.numel() * w.element_size()
        parent, name = _parent_and_name_of(model, path)
        # Tier 0: ネイティブ移動 (Parameter identityは維持される)
        if self.is_cuda and nbytes <= self.vram_budget:
            try:
                lin.to(self.device)
                self.vram_budget -= nbytes
                self.stats.vram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_vram += 1
                self._placed.add(id(lin))
                return
            except Exception as e:  # noqa: BLE001
                if not is_cuda_oom(e):
                    raise
                cuda_empty_cache()
                self.vram_budget = max(0, self.vram_budget - (1024 ** 3))
        # CPU実行 & DRAMに載る → ネイティブのまま (高速経路)
        if not self.is_cuda:
            if (not self._disk_allowed()) or nbytes <= self.dram_budget:
                if self._disk_allowed():
                    self.dram_budget -= nbytes
                self.stats.dram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_dram += 1
                self._placed.add(id(lin))
                return
        # Tier 1/2: OffloadLinearへラップ (重みはcpu/diskに残る)
        wrapped = OffloadLinear(w.detach().clone(), lin.bias)
        if self._disk_allowed() and nbytes > self.dram_budget:
            try:
                wrapped.tqa_to_disk(self.store)
            except Exception:
                return   # 書き出し失敗: 次のsweepで再試行
            self.stats.ssd_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_ssd += 1
        else:
            if self._disk_allowed():
                self.dram_budget -= nbytes
            self.stats.dram_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_dram += 1
        parent._modules[name] = wrapped
        self._fix_registry(registry, {id(lin): wrapped})
        self._placed.add(id(lin))

    # ------------------------------------------------------------ 個別配置

    def _place_embedding(self, model: nn.Module, emb: nn.Module, path: str,
                         tied_emb_weight, lm_head) -> None:
        w = getattr(emb, "weight", None)
        if w is None or not torch.is_tensor(w) or w.is_meta:
            return
        nbytes = w.numel() * w.element_size()
        parent, name = _parent_and_name_of(model, path)
        # Tier 0
        if self.is_cuda and nbytes <= self.vram_budget:
            try:
                emb.to(self.device)   # in-place移動 (tieは同一Parameterのため自動維持)
                self.vram_budget -= nbytes
                self.stats.vram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_vram += 1
                return
            except Exception as e:  # noqa: BLE001
                if not is_cuda_oom(e):
                    raise
                cuda_empty_cache()
                self.vram_budget = max(0, self.vram_budget - (1024 ** 3))
        # CPU実行 & DRAMに載る → ネイティブのまま (高速経路)
        if not self.is_cuda:
            if not self._disk_allowed() or nbytes <= self.dram_budget:
                if self._disk_allowed():
                    self.dram_budget -= nbytes
                self.stats.dram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_dram += 1
                return
            # SSD層へ
            wrapped = OffloadEmbedding(w.detach().clone())
            wrapped.tqa_to_disk(self.store)
            parent._modules[name] = wrapped
            self.stats.ssd_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_ssd += 1
            self._retie_lm_head(model, w, tied_emb_weight, lm_head, wrapped)
            return
        # CUDA実行・VRAM外: OffloadEmbedding (cpu home) または SSD
        wrapped = OffloadEmbedding(w.detach().clone())
        if self._disk_allowed() and nbytes > self.dram_budget:
            wrapped.tqa_to_disk(self.store)
            self.stats.ssd_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_ssd += 1
        else:
            if self._disk_allowed():
                self.dram_budget -= nbytes
            self.stats.dram_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_dram += 1
        parent._modules[name] = wrapped
        self._retie_lm_head(model, w, tied_emb_weight, lm_head, wrapped)

    def _retie_lm_head(self, model: nn.Module, orig_w, tied_emb_weight,
                       lm_head, emb_wrapper) -> None:
        """tieされたlm_headを埋め込みと同じバッキングを共有する
        OffloadLinearへ差し替える (元Parameter参照のままでは cuda入力×
        cpu重み のdevice不一致になるため)。"""
        if orig_w is not tied_emb_weight or lm_head is None \
                or not isinstance(lm_head, nn.Linear):
            return
        lm_path = None
        for p, m in model.named_modules():
            if m is lm_head:
                lm_path = p
                break
        if lm_path is None:
            return
        lm_parent, lm_name = _parent_and_name_of(model, lm_path)
        lm_parent._modules[lm_name] = OffloadLinear(emb_wrapper._w,
                                                    lm_head.bias)

    def _place_linear(self, model: nn.Module, registry, lin: nn.Linear,
                      path: str | None) -> None:
        if path is None or not isinstance(lin, nn.Linear):
            return
        w = lin.weight
        if w.is_meta:
            return
        nbytes = w.numel() * w.element_size()
        parent, name = _parent_and_name_of(model, path)
        # Tier 0
        if self.is_cuda and nbytes <= self.vram_budget:
            try:
                lin.to(self.device)
                self.vram_budget -= nbytes
                self.stats.vram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_vram += 1
                return
            except Exception as e:  # noqa: BLE001
                if not is_cuda_oom(e):
                    raise
                cuda_empty_cache()
                self.vram_budget = max(0, self.vram_budget - (1024 ** 3))
        # CPU実行 & DRAMに載る → ネイティブnn.Linearのまま (高速経路)
        if not self.is_cuda:
            if not self._disk_allowed() or nbytes <= self.dram_budget:
                if self._disk_allowed():
                    self.dram_budget -= nbytes
                self.stats.dram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_dram += 1
                return
        # Tier 1/2: OffloadLinearへラップ (重みはcpu/diskに残す)
        wrapped = OffloadLinear(w.detach().clone(), lin.bias)
        if self._disk_allowed() and nbytes > self.dram_budget:
            wrapped.tqa_to_disk(self.store)
            self.stats.ssd_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_ssd += 1
        else:
            if self._disk_allowed():
                self.dram_budget -= nbytes
            self.stats.dram_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_dram += 1
        parent._modules[name] = wrapped
        self._fix_registry(registry, {id(lin): wrapped})

    def _place_fused(self, model: nn.Module, tm) -> None:
        """融合3D専門家の摂動対象 (bf16 3D Parameter) の配置。

        これらはモジュール全体が単一デバイスに載る必要がある
        (ルーティングforwardが内部でF.linearするため)。
        """
        container = tm.module
        attrs = [a for a in ("gate_up_proj", "down_proj")
                 if torch.is_tensor(getattr(container, a, None))]
        if not attrs:
            return
        nbytes = sum(getattr(container, a).numel()
                     * getattr(container, a).element_size() for a in attrs)
        if not self.is_cuda:
            # CPU実行ではネイティブのまま (DRAM)
            self.stats.dram_weights_gb += nbytes / (1024 ** 3)
            self.stats.n_modules_dram += 1
            return
        if nbytes <= self.vram_budget:
            try:
                for a in attrs:
                    t = getattr(container, a)
                    setattr(container, a, torch.nn.Parameter(
                        t.data.to(self.device), requires_grad=False))
                self.vram_budget -= nbytes
                self.stats.vram_weights_gb += nbytes / (1024 ** 3)
                self.stats.n_modules_vram += 1
                return
            except Exception as e:  # noqa: BLE001
                if not is_cuda_oom(e):
                    raise
                cuda_empty_cache()
        raise RuntimeError(tr("offload_fused_vram",
                              gb=nbytes / (1024 ** 3),
                              free=max(0.0, self.vram_budget / (1024 ** 3))))

    # ------------------------------------------------------------ 実行中OOM対応

    def handle_oom(self) -> bool:
        """CUDA OOM時に呼ぶ: VRAMの重みを一段下げて空きを作る。
        戻り値: 何か解放できたら True。"""
        if not self.is_cuda:
            return False
        freed = False
        # 1) 脱量子化キャッシュ (共有WSTATE) を縮小
        try:
            from .quant4 import PackedInt4Linear
            if PackedInt4Linear._WSTATE.get("budget", 0) > 0:
                PackedInt4Linear.shrink_weight_cache(0.5)
                freed = True
        except Exception:
            pass
        # 2) VRAM上のINT4モジュールをいくつかDRAMへ降格
        n_demote = max(1, len(self._gpu_int4) // 8)
        for _ in range(n_demote):
            if not self._gpu_int4:
                break
            mod = self._gpu_int4.pop()
            try:
                mod.tqa_to_cpu()
                self.stats.demotions_runtime += 1
                freed = True
            except Exception:
                self._gpu_int4.append(mod)
                break
        cuda_empty_cache()
        return freed

    def release_weight_caches(self) -> None:
        """出力直前などに重みキャッシュだけ解放する (重み配置は維持)。"""
        try:
            from .quant4 import PackedInt4Linear
            PackedInt4Linear.clear_weight_cache()
        except Exception:
            pass
        cuda_empty_cache()

    def cleanup(self) -> None:
        if self.store is not None:
            self.store.cleanup()


# ---------------------------------------------------------------- ユーティリティ


def _parent_and_name_of(model: nn.Module, path: str) -> tuple[nn.Module, str]:
    parts = path.split(".")
    parent: nn.Module = model
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    return parent, parts[-1]


# ---------------------------------------------------------------- グローバル (OOMフック)

# surrogate等から参照する「実行中のOffloadManager」(cliが設定する)。
_ACTIVE: "OffloadManager | None" = None


def set_active(mgr: OffloadManager | None) -> None:
    global _ACTIVE
    _ACTIVE = mgr


def active() -> OffloadManager | None:
    return _ACTIVE


def handle_oom_global() -> bool:
    """どこからでも呼べるOOM対応 (activeなOffloadManagerへ委譲)。"""
    mgr = _ACTIVE
    if mgr is None:
        cuda_empty_cache()
        return False
    return mgr.handle_oom()
