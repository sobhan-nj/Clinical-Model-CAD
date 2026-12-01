"""
Zero-Dependency Belief-Guided + BM25 Hybrid Knowledge Base Retriever.
Reads CLINICAL_GUIDELINES_KB.md (and optional knowledge_base/*.md) as single source of truth
so every diagnostic question, rule-out, and decision tree step traces to verifiable guidelines.
"""

import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple
from cad_engine.models import KBChunk


# Maps section headings in CLINICAL_GUIDELINES_KB.md to canonical condition/domain keys
SECTION_KEY_MAP: List[Tuple[str, str, str]] = [
    ("DSM-5-TR", "PANIC_DISORDER", "APA DSM-5-TR (2022) Panic Disorder 300.01 (F41.0)"),
    ("NICE CG113", "PANIC_DISORDER", "NICE Clinical Guideline CG113 & APA Panic Disorder Practice Guideline"),
    ("2017 ACC/AHA/HRS Guideline", "SYNCOPE_PRESYNCOPE", "Shen WK et al., 2017 ACC/AHA/HRS Syncope Guideline (Circulation 2017;136:e60-e122)"),
    ("2015 ACC/AHA/HRS Guideline", "PSVT", "Page RL et al., 2015 ACC/AHA/HRS SVT Guideline (Circulation 2016;133:e506-e574)"),
    ("Pheochromocytoma", "PHEOCHROMOCYTOMA", "Lenders JWM et al., 2014 Endocrine Society Pheochromocytoma Guideline (JCEM 2014;99:1915-1942)"),
    ("Adult Hypoglycemic Disorders", "HYPOGLYCEMIA", "Cryer PE et al., 2009 Endocrine Society Hypoglycemia Guideline (JCEM 2009;94:709-728)"),
    ("Hyperthyroidism", "HYPERTHYROIDISM", "Ross DS et al., 2016 ATA Hyperthyroidism Guidelines (Thyroid 2016;26:1343-1421)"),
    ("Pulmonary Embolism", "PULMONARY_EMBOLISM", "ESC Acute PE Guidelines + Wells Score & PERC Rule"),
    ("Nocturnal Asthma", "NOCTURNAL_ASTHMA", "GINA Global Strategy for Asthma Management and Prevention (2023)"),
    ("Sleep & Neurological Mimics", "SLEEP_NEURO_MIMICS", "ICSD-3 / AASM Sleep Parasomnias & Frontal/Temporal Lobe Epilepsy Criteria"),
    ("Cardiovascular & Toxicological Mimics", "CARDIO_TOX_MIMICS", "AHA SCAD Statement / HRS POTS Consensus / Sympathomimetic Toxicology"),
    ("LAB NOISE", "LAB_NOISE", "Catecholamine Demargination & Hyperventilation Acid-Base Physiology"),
]


class KBRetriever:
    """Hybrid retriever combining deterministic hypothesis lookup with BM25 lexical scoring."""

    def __init__(self, base_dir: Optional[str] = None):
        if base_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.base_dir = base_dir
        self.chunks: List[KBChunk] = []
        self._doc_freqs: Counter = Counter()
        self._avg_dl: float = 1.0
        self._load_all_markdown_sources()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9\u0600-\u06FF]+", text.lower())

    def _infer_meta(self, title: str, content: str) -> Tuple[str, str]:
        # Match heading/title first to avoid cross-reference mentions in body (e.g., "after excluding pheochromocytoma")
        for pattern, key, citation in SECTION_KEY_MAP:
            if pattern.lower() in title.lower():
                return key, citation
        for pattern, key, citation in SECTION_KEY_MAP:
            if pattern.lower() in content.lower():
                return key, citation
        return "GENERAL_CLINICAL", title

    def _load_markdown_file(self, path: str, prefix: str):
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        # Split by level-2 or level-3 markdown headings
        sections = re.split(r"\n(?=##+ )", raw)
        idx = 0
        for sec in sections:
            sec = sec.strip()
            if not sec or (sec.startswith("# ") and "\n##" in sec):
                continue
            lines = sec.splitlines()
            title = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:]).strip()
            if lines[0].startswith("# ") or len(body) < 40:
                continue
            idx += 1
            cond_key, citation = self._infer_meta(title, body)
            tokens = self._tokenize(f"{title} {body}")
            top_kw = [w for w, _ in Counter(tokens).most_common(12) if len(w) > 3]
            self.chunks.append(
                KBChunk(
                    chunk_id=f"{prefix}-{idx:02d}",
                    title=title,
                    condition_key=cond_key,
                    keywords=top_kw,
                    citation=citation,
                    content=sec,
                )
            )

    def _load_all_markdown_sources(self):
        self.chunks = []
        kb_main = os.path.join(self.base_dir, "CLINICAL_GUIDELINES_KB.md")
        self._load_markdown_file(kb_main, "KB")

        kb_dir = os.path.join(self.base_dir, "knowledge_base")
        if os.path.isdir(kb_dir):
            for fname in sorted(os.listdir(kb_dir)):
                if fname.endswith(".md"):
                    self._load_markdown_file(
                        os.path.join(kb_dir, fname),
                        fname.replace(".md", "").upper()[:10],
                    )

        # Build BM25 index
        self._doc_freqs = Counter()
        total_len = 0
        for ch in self.chunks:
            toks = self._tokenize(ch.content)
            total_len += len(toks)
            for t in set(toks):
                self._doc_freqs[t] += 1
        self._avg_dl = total_len / max(1, len(self.chunks))

    def _bm25_score(self, query_tokens: List[str], chunk: KBChunk, k1: float = 1.5, b: float = 0.75) -> float:
        doc_tokens = self._tokenize(chunk.content)
        dl = len(doc_tokens)
        tf = Counter(doc_tokens)
        n_docs = max(1, len(self.chunks))
        score = 0.0
        for qt in query_tokens:
            if qt not in tf:
                continue
            df = self._doc_freqs.get(qt, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            freq = tf[qt]
            denom = freq + k1 * (1 - b + b * (dl / max(1.0, self._avg_dl)))
            score += idf * (freq * (k1 + 1) / max(1e-6, denom))
        return score

    def retrieve(
        self,
        active_conditions: List[str],
        query_text: str = "",
        include_lab_noise: bool = False,
        max_chunks: int = 4,
    ) -> List[KBChunk]:
        """
        Belief-guided + BM25 hybrid retrieval:
        1. Guarantee recall for top active hypotheses + syncope/presyncope + lab noise if labs exist.
        2. Rank/supplement with BM25 matches against patient query/symptoms.
        """
        selected: Dict[str, KBChunk] = {}

        # 1. Deterministic hypothesis-keyed lookup (zero miss on critical rules)
        target_keys = list(active_conditions)
        if "SYNCOPE_PRESYNCOPE" not in target_keys:
            target_keys.append("SYNCOPE_PRESYNCOPE")
        if include_lab_noise and "LAB_NOISE" not in target_keys:
            target_keys.append("LAB_NOISE")

        for key in target_keys:
            for ch in self.chunks:
                if ch.condition_key == key and ch.chunk_id not in selected:
                    selected[ch.chunk_id] = ch
                    if len(selected) >= max_chunks and not query_text:
                        break

        # 2. BM25 lexical boost from query_text (catches custom/unexpected cases like OSA/seizure)
        if query_text.strip():
            q_tokens = self._tokenize(query_text)
            # Add Persian->English clinical bridge terms for better lexical match
            bridge = {
                "خس": "wheezing asthma",
                "گزگز": "paresthesias hypocapnia",
                "سردرد": "headache pheochromocytoma",
                "عرق": "diaphoresis sweating",
                "کلید": "switch svt",
                "ناگهانی": "abrupt svt",
                "قند": "glucose hypoglycemia",
                "شیرین": "glucose carbohydrate",
                "لاغری": "weight hyperthyroidism",
                "گرما": "heat hyperthyroidism",
                "قرص": "estrogen ocp embolism",
                "پا": "leg embolism dvt",
                "سینه": "chest pleuritic embolism",
                "خواب": "sleep nocturnal",
            }
            for fa_term, en_terms in bridge.items():
                if fa_term in query_text:
                    q_tokens.extend(en_terms.split())

            scored = [
                (self._bm25_score(q_tokens, ch), ch)
                for ch in self.chunks
            ]
            scored.sort(key=lambda x: x[0], reverse=True)
            for sc, ch in scored:
                if sc > 0.5 and ch.chunk_id not in selected and len(selected) < max_chunks + 2:
                    selected[ch.chunk_id] = ch

        return list(selected.values())[: max_chunks + 2]

    def format_for_prompt(self, chunks: List[KBChunk], max_chars: int = 7000) -> str:
        if not chunks:
            return "No KB chunks retrieved."
        parts = []
        used = 0
        for ch in chunks:
            block = f"[{ch.chunk_id} | {ch.citation}]\n{ch.content}\n"
            if used + len(block) > max_chars and parts:
                break
            parts.append(block)
            used += len(block)
        return "\n---\n".join(parts)
