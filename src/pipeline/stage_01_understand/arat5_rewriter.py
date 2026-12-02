import logging
import os

# Prevent Intel OMP library duplication crash on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from src.config import ARAT5_DEVICE, ARAT5_MODEL_NAME, ENABLE_ARAT5_REWRITER

TASK_PREFIX = "حول إلى الفصحى: "

logger = logging.getLogger("arat5_rewriter")

_ARABIC_LETTERS = set("ابتثجحخدذرزسشصضطظعغفقكلمنهويةىءأإآؤئ")


def is_usable_rewrite(candidate: str, original: str) -> bool:
    """Sanity-check a model rewrite; reject garbage so the original is used.

    A rewrite is accepted only if it is mostly Arabic letters, is not a
    repetition loop, and shares at least one word stem with the original
    question (a rewrite of "كم رسم الاشتراك" must still be about the same thing).
    """
    text = (candidate or "").strip()
    if len(text) < 3:
        return False
    non_space = sum(1 for ch in text if not ch.isspace())
    letters = sum(1 for ch in text if ch in _ARABIC_LETTERS)
    if not non_space or letters / non_space < 0.6:
        return False
    tokens = text.split()
    if len(tokens) >= 4 and len(set(tokens)) <= max(1, len(tokens) // 4):
        return False
    orig_stems = {t[:4] for t in (original or "").split() if len(t) >= 3}
    new_stems = {t[:4] for t in tokens if len(t) >= 3}
    if orig_stems and new_stems and not (orig_stems & new_stems):
        return False
    return True


def _torch():
    """Import torch lazily; return the module or None when unavailable.

    Importing torch at module scope made ``stage_01`` (and therefore the whole
    query-understanding layer) unimportable without the full DL stack. Keeping it
    lazy means the pure-Python parts — normalization, intent classification —
    remain usable and testable everywhere.
    """
    try:
        import torch  # noqa: PLC0415
        return torch
    except Exception:  # noqa: BLE001
        return None


def _cuda_available() -> bool:
    torch = _torch()
    try:
        return bool(torch and torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


class AraT5DialectRewriter:
    """
    Neural Dialect-to-MSA Rewriter & Multi-Turn Query Condensation Layer using fine-tuned AraT5.
    Translates Jordanian / Levantine dialectal Arabic into formal Modern Standard Arabic (MSA)
    and condenses conversational history into standalone search queries.
    """

    def __init__(self, model_name: str = ARAT5_MODEL_NAME, enable: bool = ENABLE_ARAT5_REWRITER):
        self.model_name = model_name
        self.enable = enable
        self.tokenizer = None
        self.model = None
        dev_req = str(ARAT5_DEVICE).lower()
        self.device = "cuda" if (dev_req == "cuda" and _cuda_available()) else "cpu"

    def warmup(self) -> bool:
        """Eagerly load the model (called at startup). Returns True if usable."""
        if not self.enable:
            return False
        self._lazy_load()
        return bool(self.model and self.tokenizer)

    def _lazy_load(self):
        if self.tokenizer is None and self.enable:
            torch = _torch()
            if torch is None:
                logger.warning(
                    "torch is not installed; AraT5 rewriting disabled (normalization only)."
                )
                self.enable = False
                return
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                logger.info("Loading AraT5 model '%s' on %s...", self.model_name, self.device)
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)

                if self.device == "cuda":
                    # Use bfloat16 if supported (prevents T5 float16 NaN crashes)
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
                    self.model = AutoModelForSeq2SeqLM.from_pretrained(
                        self.model_name,
                        torch_dtype=dtype
                    ).to(self.device)
                else:
                    self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)

                self.model.eval()
                logger.info("AraT5 model '%s' ready on %s.", self.model_name, self.device.upper())
            except Exception as e:
                logger.warning(
                    "Could not load AraT5 model '%s': %s. Falling back to normalization only.",
                    self.model_name, e,
                )
                self.enable = False

    def rewrite_to_msa(self, dialect_text: str) -> str:
        """
        Translates a Jordanian dialect text query into formal Modern Standard Arabic (MSA).
        Returns clean MSA text string.
        """
        if not dialect_text or not dialect_text.strip() or not self.enable:
            return dialect_text

        self._lazy_load()
        if not self.model or not self.tokenizer:
            return dialect_text

        torch = _torch()
        try:
            raw = dialect_text.strip()
            text_to_encode = TASK_PREFIX + raw if not raw.startswith(TASK_PREFIX) else raw
            inputs = self.tokenizer(text_to_encode, return_tensors="pt", max_length=128, truncation=True).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=32,
                    num_beams=1,
                    early_stopping=True
                )

            msa_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            if is_usable_rewrite(msa_text, raw):
                return msa_text
            logger.info("AraT5 output rejected as unusable: %r", msa_text[:80])
            return dialect_text
        except Exception as err:
            logger.warning("AraT5 rewriting failed: %s", err)
            return dialect_text
