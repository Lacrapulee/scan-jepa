"""Embeddings de code par un modèle pré-entraîné gelé (UniXcoder).

Analogie vision : remplacer l'histogramme de couleurs d'un patch par
l'embedding d'un ViT pré-entraîné. Le modèle a lu des millions de dépôts : il
« sait » qu'un `system("curl … | sh")` n'est pas une ligne comme les autres.

  - poids chargés en safetensors, SANS trust_remote_code : aucun code
    téléchargé n'est exécuté (voir data/models/unixcoder-base/REVISION) ;
  - texte long : découpé en morceaux de `max_tokens`, embedding = moyenne des
    morceaux pondérée par leur longueur, puis normalisation L2 ;
  - cache disque indexé par SHA-256(révision du modèle + texte) : un commit ne
    ré-encode que les unités dont le texte a changé.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

DEFAULT_MODEL = Path("data/models/unixcoder-base")
EMBED_DIM = 768
MAX_TEXT_TOKENS = 4096  # au-delà, on tronque (8 morceaux de 512)


class EmbeddingCache:
    """Cache clé → vecteur fp16, réparti en 256 fichiers selon le préfixe de la clé."""

    def __init__(self, cache_dir: Path | None):
        self.dir = Path(cache_dir) if cache_dir else None
        self.shards: dict[str, dict[str, torch.Tensor]] = {}
        self.dirty: set[str] = set()

    def _shard(self, key: str) -> dict[str, torch.Tensor]:
        sid = key[:2]
        if sid not in self.shards:
            path = self.dir / f"{sid}.pt" if self.dir else None
            self.shards[sid] = (torch.load(path, weights_only=True)
                                if path and path.exists() else {})
        return self.shards[sid]

    def get(self, key: str) -> torch.Tensor | None:
        return self._shard(key).get(key)

    def put(self, key: str, vec: torch.Tensor) -> None:
        self._shard(key)[key] = vec.detach().to("cpu", torch.float16)
        self.dirty.add(key[:2])

    def flush(self) -> None:
        if not self.dir:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        for sid in self.dirty:
            torch.save(self.shards[sid], self.dir / f"{sid}.pt")
        self.dirty.clear()


class CodeEmbedder:
    def __init__(self, model_dir: Path = DEFAULT_MODEL, device: str | None = None,
                 max_tokens: int = 512, batch_size: int = 32, cache_dir: Path | None = None):
        from transformers import AutoTokenizer, RobertaModel

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = RobertaModel.from_pretrained(model_dir, use_safetensors=True,
                                                  torch_dtype=dtype).to(self.device).eval()
        self.revision = (Path(model_dir) / "REVISION").read_text().strip() \
            if (Path(model_dir) / "REVISION").exists() else str(model_dir)
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.cache = EmbeddingCache(cache_dir)
        # Format UniXcoder pour l'encodage seul : <s> <encoder-only> </s> code </s>
        self.prefix = [self.tok.cls_token_id,
                       self.tok.convert_tokens_to_ids("<encoder-only>"),
                       self.tok.sep_token_id]
        self.suffix = [self.tok.sep_token_id]

    def key(self, text: str) -> str:
        # max_tokens dans la clé : le découpage change le vecteur des textes longs
        raw = f"{self.revision}\0{self.max_tokens}\0{text}"
        return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()

    def _chunks(self, text: str) -> list[list[int]]:
        ids = self.tok(text, add_special_tokens=False, truncation=True,
                       max_length=MAX_TEXT_TOKENS)["input_ids"]
        size = self.max_tokens - len(self.prefix) - len(self.suffix)
        return [self.prefix + ids[i:i + size] + self.suffix
                for i in range(0, max(len(ids), 1), size)]

    @torch.no_grad()
    def _encode_chunks(self, chunks: list[list[int]]) -> torch.Tensor:
        """Moyenne des états cachés (hors remplissage) pour chaque morceau."""
        out = torch.empty(len(chunks), EMBED_DIM)
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            width = max(len(chunks[i]) for i in idx)
            ids = torch.full((len(idx), width), self.tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, : len(chunks[i])] = torch.tensor(chunks[i])
                att[r, : len(chunks[i])] = 1
            ids, att = ids.to(self.device), att.to(self.device)
            h = self.model(input_ids=ids, attention_mask=att).last_hidden_state.float()
            m = att.unsqueeze(-1).float()
            out[idx] = ((h * m).sum(1) / m.sum(1)).cpu()
        return out

    def embed(self, texts: list[str]) -> torch.Tensor:
        """(len(texts), 768), normalisés L2. Texte vide → vecteur nul."""
        result = torch.zeros(len(texts), EMBED_DIM)
        todo: dict[str, list[int]] = {}
        for i, t in enumerate(texts):
            if not t.strip():
                continue
            k = self.key(t)
            cached = self.cache.get(k)
            if cached is not None:
                result[i] = cached.float()
            else:
                todo.setdefault(k, []).append(i)
        if todo:
            keys = list(todo)
            chunk_lists = [self._chunks(texts[todo[k][0]]) for k in keys]
            flat = [c for cl in chunk_lists for c in cl]
            enc = self._encode_chunks(flat)
            pos = 0
            for k, cl in zip(keys, chunk_lists):
                w = torch.tensor([len(c) for c in cl], dtype=torch.float32)
                v = (enc[pos:pos + len(cl)] * w.unsqueeze(1)).sum(0) / w.sum()
                pos += len(cl)
                v = v / v.norm().clamp_min(1e-8)
                self.cache.put(k, v)
                for i in todo[k]:
                    result[i] = v
        return result
