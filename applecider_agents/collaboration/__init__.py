"""Multi-Agent collaborative investigation and transient discovery for AppleCiDEr."""
from .schemas import SpecialistAssessment, DebateMessage, DiscoveryReport
from .specialists import TriageSpecialist, PhotometrySpecialist, AnomalySpecialist, ContextSpecialist, SpectroscopySpecialist
from .lead_scientist import LeadScientist
from .workflow import collaborate
from .falsifier import apply_evidence_gated_falsifier

__all__ = [
    "SpecialistAssessment",
    "DebateMessage",
    "DiscoveryReport",
    "TriageSpecialist",
    "PhotometrySpecialist",
    "AnomalySpecialist",
    "ContextSpecialist",
    "SpectroscopySpecialist",
    "LeadScientist",
    "collaborate",
    "apply_evidence_gated_falsifier",
]
