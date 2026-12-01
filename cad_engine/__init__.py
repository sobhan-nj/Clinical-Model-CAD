"""
Traceable Clinical CAD Engine Package.
Exports the unified POMDP ClinicalWorldEngine, KBRetriever, LLMClient, CostTracker, and Case Presets.
"""

from cad_engine.engine import ClinicalWorldEngine, format_report_markdown
from cad_engine.kb_retriever import KBRetriever
from cad_engine.llm_client import COST_TRACKER, CostTracker, LLMClient
from cad_engine.models import CADFinalReport
from cad_engine.protocols import CASE_PRESETS, CONDITIONS

__all__ = [
    "ClinicalWorldEngine",
    "KBRetriever",
    "LLMClient",
    "CostTracker",
    "COST_TRACKER",
    "CASE_PRESETS",
    "CONDITIONS",
    "CADFinalReport",
    "format_report_markdown",
]
