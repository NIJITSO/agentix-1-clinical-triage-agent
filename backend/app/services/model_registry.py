"""One owner for every pretrained model in Agentix_1.

The registry loads Hugging Face models lazily, keeps them in memory, and reports
an honest state for each tool. It never hides a failure: a tool that cannot
reach its model falls back to its deterministic clinical engine and says so.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from app.config import settings

logger = logging.getLogger("agentix.models")

ModelStateName = Literal["idle", "loading", "ready", "unavailable", "disabled"]


class ModelUnavailable(RuntimeError):
    """Raised when a pretrained model cannot run; the caller must use its fallback."""


@dataclass
class ModelState:
    key: str
    tool_ids: list[str]
    model_id: str
    backend: str
    purpose: str
    state: ModelStateName = "idle"
    device: str = "cpu"
    load_ms: float | None = None
    last_error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "tool_ids": list(self.tool_ids),
            "model_id": self.model_id,
            "backend": self.backend,
            "purpose": self.purpose,
            "state": self.state,
            "device": self.device,
            "load_ms": self.load_ms,
            "last_error": self.last_error,
            "extra": dict(self.extra),
        }


class PretrainedModelRegistry:
    """Thread-safe lazy loader for the clinical models used by the tools."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot_lock = threading.Lock()
        self._snapshot: list[dict[str, Any]] = []
        self._states: dict[str, ModelState] = {}
        self._cache: dict[str, Any] = {}
        self._preload_started = False
        self._build_specs()
        self._refresh_snapshot()

    # ------------------------------------------------------------------ specs
    def _build_specs(self) -> None:
        self._states = {
            "clinical_ner": ModelState(
                key="clinical_ner",
                tool_ids=["TOOL_01"],
                model_id=settings.ner_model,
                backend="huggingface-transformers",
                purpose="Biomedical named-entity recognition over the clinical narrative",
            ),
            "vital_rules": ModelState(
                key="vital_rules",
                tool_ids=["TOOL_02"],
                model_id="RCP-NEWS2-2017 + PALS-2020 rule engine",
                backend="deterministic-clinical-engine",
                purpose="Vital-sign validation and NEWS2 scoring (no weights, cannot be disabled)",
                state="ready",
                device="cpu",
            ),
            "chest_xray": ModelState(
                key="chest_xray",
                tool_ids=["TOOL_03"],
                model_id=settings.imaging_checkpoint,
                backend="torchxrayvision",
                purpose="Chest X-ray abnormality model (DenseNet-121)",
                state="idle",
                device=self._preferred_device(),
            ),
            "biomedical_embeddings": ModelState(
                key="biomedical_embeddings",
                tool_ids=["TOOL_04"],
                model_id=settings.embedding_model,
                backend="huggingface-transformers",
                purpose="Biomedical sentence embeddings for protocol retrieval",
            ),
            "risk_scores": ModelState(
                key="risk_scores",
                tool_ids=["TOOL_05"],
                model_id="NEWS2 + qSOFA + deterministic guardrails",
                backend="deterministic-clinical-engine",
                purpose="Clinical risk scoring (guideline rules, no weights)",
                state="ready",
                device="cpu",
            ),
            "patient_record": ModelState(
                key="patient_record",
                tool_ids=["TOOL_06"],
                model_id="SQLite encounter store",
                backend="deterministic-data-engine",
                purpose="Encounter read and write (no weights)",
                state="ready",
                device="cpu",
            ),
            "local_llm": ModelState(
                key="local_llm",
                tool_ids=["TOOL_07", "AGENT"],
                model_id=settings.hf_llm_model,
                backend="huggingface-transformers",
                purpose="Local language model: next-step choice, report summary",
            ),
            "escalation": ModelState(
                key="escalation",
                tool_ids=["TOOL_08"],
                model_id="Deterministic escalation dispatcher",
                backend="deterministic-safety-engine",
                purpose="Critical alert dispatch (cannot be skipped or disabled)",
                state="ready",
                device="cpu",
            ),
        }

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _preferred_device() -> str:
        if settings.model_device == "cpu":
            return "cpu"
        try:
            import torch  # type: ignore

            if settings.model_device in ("auto", "cuda") and torch.cuda.is_available():
                return "cuda"
        except Exception:  # pragma: no cover - torch is optional
            pass
        return "cpu"

    def _torch_index(self) -> int:
        return 0 if self._preferred_device() == "cuda" else -1

    def _refresh_snapshot(self) -> None:
        """Keep a read copy of the state so status() never waits on a model load."""
        data = sorted(
            (state.to_dict() for state in self._states.values()),
            key=lambda item: item["tool_ids"][0],
        )
        with self._snapshot_lock:
            self._snapshot = data

    def _fail(self, key: str, exc: Exception | str) -> ModelUnavailable:
        message = str(exc)
        with self._lock:
            state = self._states[key]
            state.state = "unavailable"
            state.last_error = message
            self._refresh_snapshot()
        logger.warning("Model '%s' unavailable: %s", key, message)
        return ModelUnavailable(f"{key}: {message}")

    def _begin(self, key: str) -> None:
        with self._lock:
            self._states[key].state = "loading"
            self._refresh_snapshot()

    def _done(self, key: str, started: float, device: str) -> None:
        with self._lock:
            state = self._states[key]
            state.state = "ready"
            state.device = device
            state.load_ms = round((time.perf_counter() - started) * 1000.0, 1)
            state.last_error = None
            self._refresh_snapshot()

    def _enabled(self, key: str) -> None:
        if not settings.enable_local_models:
            with self._lock:
                self._states[key].state = "disabled"
                self._states[key].last_error = "AGENTIX_ENABLE_LOCAL_MODELS is false"
                self._refresh_snapshot()
            raise ModelUnavailable(f"{key}: local models are disabled by configuration")

    # --------------------------------------------------------------- loaders
    def _load_ner(self) -> Any:
        self._enabled("clinical_ner")
        with self._lock:
            if "clinical_ner" in self._cache:
                return self._cache["clinical_ner"]
            self._begin("clinical_ner")
            started = time.perf_counter()
            try:
                from transformers import (  # type: ignore
                    AutoModelForTokenClassification,
                    AutoTokenizer,
                    pipeline,
                )

                tokenizer = AutoTokenizer.from_pretrained(settings.ner_model)
                model = AutoModelForTokenClassification.from_pretrained(settings.ner_model)
                labels = [str(v) for v in (getattr(model.config, "id2label", {}) or {}).values()]
                if not labels or set(labels) == {"LABEL_0", "LABEL_1"}:
                    raise ValueError(f"checkpoint exposes no NER label schema (found: {labels[:6]})")
                device_idx = self._torch_index()
                pipe = pipeline(
                    "token-classification",
                    model=model,
                    tokenizer=tokenizer,
                    aggregation_strategy="simple",
                    device=device_idx,
                )
                self._cache["clinical_ner"] = pipe
                with self._lock:
                    self._states["clinical_ner"].extra["labels"] = labels
                self._done("clinical_ner", started, self._preferred_device())
                logger.info("Loaded NER model %s", settings.ner_model)
                return pipe
            except Exception as exc:
                raise self._fail("clinical_ner", exc) from exc

    def _load_embeddings(self) -> Any:
        self._enabled("biomedical_embeddings")
        with self._lock:
            if "biomedical_embeddings" in self._cache:
                return self._cache["biomedical_embeddings"]
            self._begin("biomedical_embeddings")
            started = time.perf_counter()
            try:
                import torch  # type: ignore
                from transformers import AutoModel, AutoTokenizer  # type: ignore

                device = self._preferred_device()
                tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)
                model = AutoModel.from_pretrained(settings.embedding_model)
                model.eval()
                if device == "cuda":
                    model = model.to("cuda")
                bundle = (tokenizer, model, device)
                self._cache["biomedical_embeddings"] = bundle
                self._done("biomedical_embeddings", started, device)
                logger.info("Loaded embedding model %s", settings.embedding_model)
                return bundle
            except Exception as exc:
                raise self._fail("biomedical_embeddings", exc) from exc

    def _load_llm(self) -> Any:
        self._enabled("local_llm")
        with self._lock:
            if "local_llm" in self._cache:
                return self._cache["local_llm"]
            self._begin("local_llm")
            started = time.perf_counter()
            try:
                import torch  # type: ignore
                from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

                device = self._preferred_device()
                tokenizer = AutoTokenizer.from_pretrained(settings.hf_llm_model)
                dtype = torch.float16 if device == "cuda" else torch.float32
                model = AutoModelForCausalLM.from_pretrained(settings.hf_llm_model, dtype=dtype)
                model.eval()
                if device == "cuda":
                    model = model.to("cuda")
                bundle = (tokenizer, model, device)
                self._cache["local_llm"] = bundle
                self._done("local_llm", started, device)
                logger.info("Loaded local LLM %s on %s", settings.hf_llm_model, device)
                return bundle
            except Exception as exc:
                raise self._fail("local_llm", exc) from exc

    # ------------------------------------------------------------------ calls
    def ner(self, text: str) -> list[dict[str, Any]]:
        """Return entity spans: word, entity_group, score, start, end."""
        if not (text or "").strip():
            return []
        pipe = self._load_ner()
        with self._lock:
            raw = pipe(text[:4000])
        if isinstance(raw, dict):
            raw = [raw]
        return [
            {
                "word": str(item.get("word") or ""),
                "entity_group": str(item.get("entity_group") or ""),
                "score": round(float(item.get("score") or 0.0), 4),
                "start": item.get("start"),
                "end": item.get("end"),
            }
            for item in raw
            if item.get("word")
        ]

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized sentence embeddings.

        Texts are embedded in batches of AGENTIX_EMBEDDING_BATCH_SIZE (default 8)
        so a bulk ingestion job does not raise peak VRAM on a 4 GB GPU. The
        vectors are the same as a single call would return.
        """
        if not texts:
            return np.zeros((0, 1), dtype=float)
        tokenizer, model, device = self._load_embeddings()
        batch_size = max(1, int(settings.embedding_batch_size or 8))
        try:
            import torch  # type: ignore

            chunks: list[np.ndarray] = []
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
                batch = tokenizer(
                    batch_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
                )
                if device == "cuda":
                    batch = {k: v.to("cuda") for k, v in batch.items()}
                with torch.inference_mode():
                    output = model(**batch)
                mask = batch["attention_mask"].unsqueeze(-1).float()
                summed = (output.last_hidden_state.float() * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-6)
                vectors = (summed / counts).cpu().numpy()
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                chunks.append(np.divide(vectors, np.where(norms == 0, 1.0, norms)))
            return np.vstack(chunks)
        except Exception as exc:
            raise self._fail("biomedical_embeddings", exc) from exc

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 320,
        json_mode: bool = False,
    ) -> str:
        """Run the local causal language model and return its text answer."""
        tokenizer, model, device = self._load_llm()
        try:
            import torch  # type: ignore

            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.05,
                    pad_token_id=tokenizer.eos_token_id or tokenizer.pad_token_id,
                )
            new_tokens = output[0][inputs["input_ids"].shape[-1] :]
            return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        except Exception as exc:
            raise self._fail("local_llm", exc) from exc

    # ---------------------------------------------------------------- status
    def preload(self, keys: tuple[str, ...] = ("clinical_ner", "biomedical_embeddings", "local_llm")) -> None:
        for key in keys:
            try:
                {"clinical_ner": self._load_ner,
                 "biomedical_embeddings": self._load_embeddings,
                 "local_llm": self._load_llm}[key]()
            except ModelUnavailable:
                continue

    def preload_in_background(self) -> None:
        with self._lock:
            if self._preload_started or not settings.enable_local_models:
                return
            self._preload_started = True
        threading.Thread(target=self.preload, name="model-preload", daemon=True).start()

    def mark_imaging_loaded(self, device: str, load_ms: float | None = None) -> None:
        with self._lock:
            state = self._states["chest_xray"]
            state.state = "ready"
            state.device = device
            state.load_ms = load_ms
            self._refresh_snapshot()

    def status(self) -> list[dict[str, Any]]:
        with self._snapshot_lock:
            return [dict(item) for item in self._snapshot]

    def tool_model(self, tool_name: str) -> dict[str, Any] | None:
        for state in self.status():
            if tool_name in state["tool_ids"] or tool_name.upper() in state["tool_ids"]:
                return {"model_id": state["model_id"], "backend": state["backend"], "state": state["state"]}
        return None


registry = PretrainedModelRegistry()
