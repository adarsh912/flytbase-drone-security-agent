"""Pydantic data models for telemetry, frames, alerts, indexing, and experiments."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


AlertSeverity = Literal["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
TriageDecision = Literal["EDGE_SKIPPED", "DEEP_ANALYZED"]


class Telemetry(BaseModel):
    """Drone telemetry synchronized with a captured video frame."""

    timestamp: str = Field(..., description="24h HH:MM or ISO timestamp, e.g. '00:01'")
    zone: str = Field(..., description="Property zone, e.g. 'Main Gate', 'Garage'")
    lat: float = 37.421998
    lon: float = -122.084000
    altitude_m: float = 18.0
    heading_deg: float = 90.0
    battery_pct: float = 88.0
    wind_mps: float = 3.2
    dock_state: str = "PATROL"
    motion_score: float = Field(0.0, ge=0.0, le=1.0)


class FrameInput(BaseModel):
    """Input frame + telemetry packet from simulated or live drone feed."""

    frame_id: int
    telemetry: Telemetry
    scene_description: str = Field(..., description="Raw visual observation or caption")
    detected_objects: list[str] = Field(default_factory=list)
    entity_label: str | None = Field(
        default=None, description="Normalized entity identifier, e.g. 'Blue Ford F150'"
    )
    lighting: Literal["day", "dusk", "night"] = "day"
    thermal_anomaly: bool = False
    image_url: str | None = None


class SecurityAlert(BaseModel):
    """Immediate security or safety alert raised by rule + agent reasoning."""

    alert_id: str
    frame_id: int
    timestamp: str
    zone: str
    severity: AlertSeverity
    rule_triggered: str
    message: str
    recommendation: str


class AnalyzedFrame(BaseModel):
    """Fully processed frame stored in the frame-by-frame index."""

    frame_id: int
    timestamp: str
    zone: str
    telemetry: Telemetry
    triage_decision: TriageDecision
    raw_description: str
    agent_caption: str
    detected_objects: list[str]
    entity_label: str | None = None
    visit_count: int = 0
    alert_severity: AlertSeverity = "NONE"
    alerts: list[SecurityAlert] = Field(default_factory=list)
    log_entry: str
    image_url: str | None = None
    used_llm: bool = False
    latency_ms: float = 0.0


class PatrolSummary(BaseModel):
    """Whole-video summary, entity memories, and operational recommendations."""

    run_id: str
    scenario_id: str
    scenario_title: str
    one_sentence_summary: str
    total_frames: int
    deep_analyzed_frames: int
    edge_skipped_frames: int
    compute_savings_pct: float
    total_alerts: int
    critical_alerts: int
    repeat_entities: list[str]
    recommendations: list[str]
    used_llm: bool
    engine_name: str
    frames: list[AnalyzedFrame]
    alerts: list[SecurityAlert]


class RunScenarioRequest(BaseModel):
    """Options for running a patrol scenario."""

    use_local_ollama: bool = False
    ollama_model: str = "llama3.2"


class DynamicFrameRequest(BaseModel):
    """Dynamic frame + telemetry injection payload."""

    run_id: str | None = None
    timestamp: str = "00:04"
    zone: str = "Main Gate"
    altitude_m: float = 16.0
    battery_pct: float = 82.0
    wind_mps: float = 4.0
    dock_state: str = "PATROL"
    motion_score: float = 0.78
    scene_description: str
    detected_objects: list[str] = Field(default_factory=list)
    entity_label: str | None = None
    thermal_anomaly: bool = False
    use_local_ollama: bool = False


class AskRequest(BaseModel):
    """Follow-up question over an analyzed patrol run."""

    run_id: str
    question: str
    use_local_ollama: bool = False


class AskResponse(BaseModel):
    """Citation-grounded answer to a follow-up security question."""

    answer: str
    cited_frames: list[int]
    used_llm: bool


class ModeMetrics(BaseModel):
    """Measured evaluation metrics for a single agent mode."""

    mode_name: str
    total_frames: int
    heavy_inferences: int
    compute_reduction_pct: float
    repeat_visit_accuracy: str
    loitering_alerts_raised: int
    false_positive_alerts: int
    avg_latency_ms: float
    api_cost_usd: float


class ExperimentComparison(BaseModel):
    """Side-by-side comparison of Stateless Baseline vs. 2-Tier Hybrid Agent."""

    scenario_id: str
    baseline: ModeMetrics
    hybrid: ModeMetrics
    key_findings: list[str]
