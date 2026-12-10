# Feature Spec & System Architecture: Drone Security Analyst Agent

## 1. Feature Specification

### Value to Property Owners
Docked autonomous drones generate continuous video and flight telemetry, yet human security teams cannot manually watch hours of routine perimeter patrols—and isolated frame-by-frame alerts miss cross-time patterns (like a vehicle casing a property twice in one day or a person lingering near a gate after midnight).

The **Drone Security Analyst Agent** turns raw drone video frames and telemetry into an always-on, context-aware security analyst that:
1. **Detects immediate threats** (after-hours loitering, restricted-zone intrusion, thermal/safety anomalies) and surfaces actionable mitigation recommendations.
2. **Remembers across patrols** (linking repeated entities such as `"Blue Ford F-150 entered twice today"` across separate flights/timestamps).
3. **Makes footage searchable** via a frame-by-frame index queryable by time, object, zone, or natural-language follow-up Q&A.

### Key Requirements
1. **Synchronized Multimodal Ingestion**: Ingest time-aligned drone telemetry (`timestamp`, `lat/lon`, `altitude_m`, `heading_deg`, `zone`, `dock_state`, `battery_pct`) alongside visual frames (rendered drone patrol frames or uploaded images) and text descriptions.
2. **Stateful Cross-Frame Reasoning & Rule-Based Alerting**: Combine deterministic geofence/time-window security rules (e.g., midnight loitering, restricted zone dwell) with an LLM/VLM analyst that maintains episodic entity memory across the entire patrol timeline and outputs structured logs, alerts, recommendations, and a one-sentence patrol summary.
3. **Frame-by-Frame Searchable Index & Conversational Q&A**: Persist every analyzed frame, detected object, telemetry snapshot, and alert into an indexed store (SQLite + FTS5) supporting instant queries (`"show all truck events"`, time-window filters) and citation-backed follow-up Q&A (`"What objects were in the video?"`).

---

## 2. System Architecture (2-Tier Hybrid Pipeline)

To balance **accuracy** with **24/7 multi-drone scalability**, the system avoids sending every routine frame blindly to an expensive VLM/LLM. Instead, it uses a **Two-Tier Edge-Triage + Stateful Analyst** architecture:

```
  [Simulated / Live Drone Feed]
   ├── Telemetry Stream (GPS, Alt, Zone, Time, Dock State)
   └── Video Frames (PNG/JPEG frames + scene metadata)
            │
            ▼
  ┌──────────────────────────────────────────────────────┐
  │ TIER 1: Edge Triage & Deterministic Rule Filter      │
  │ - Motion / scene-change & object-presence gate       │
  │ - Telemetry geofence & after-hours policy check      │
  │ - Filters routine clear frames -> saves ~65-80% VLM  │
  └─────────┬──────────────────────────────┬─────────────┘
            │ (Routine Clear)              │ (Interesting / Anomaly / Sampled Keyframe)
            ▼                              ▼
   [Lightweight Index]        ┌──────────────────────────────────────────┐
                              │ TIER 2: Stateful Analyst Agent             │
                              │ - Pillow CV (luma, edges, RGB signatures)│
                              │   + optional local Ollama (LLaVA/Llama)  │
                              │ - Episodic Entity Tracker (repeat visits)│
                              │ - Sliding-Window Loitering Detector      │
                              │ - Recommendation & 1-Sentence Summary    │
                              └────────────────────┬─────────────────────┘
                                                   │
            ┌──────────────────────────────────────┼──────────────────────┐
            ▼                                      ▼                      ▼
   [SQLite + FTS5 Frame Index]           [Real-Time Alert Engine]   [Q&A RAG Engine]
   (Query by time, object, zone)         (Severity + Actions)       (Frame-cited answers)
```

### Scalability Design (From 1 Docked Drone to Fleet Scale)
- **Token & Compute Reduction via Tier-1 Triage**: Routine empty-perimeter keyframes are indexed locally without calling a VLM/LLM, cutting external inference cost and latency dramatically while guaranteeing 100% frame index coverage.
- **Stateless API + Event-Driven Workers**: In production, video chunks and telemetry arrive over MQTT/Kafka; edge Jetson/dock nodes run Tier-1 YOLOv8/CLIP filtering and push only triggered keyframes + metadata to cloud Tier-2 workers.
- **Partitioned Time-Series + Vector/FTS Indexing**: Local prototype uses SQLite + FTS5 (zero-ops, sub-millisecond full-text + structured filtering); production scales horizontally to Postgres/TimescaleDB + pgvector partitioned by `property_id` and `date`.

---

## 3. Experimentation Design (Baseline vs. Hybrid Agent)
To evaluate performance quantitatively rather than guessing:
- **Baseline (Stateless Single-Frame)**: Analyzes each frame independently without cross-frame memory or Tier-1 triage.
- **Proposed (2-Tier Stateful Agent)**: Uses Tier-1 triage + sliding-window dwell tracking + entity memory + telemetry fusion.
- **Measured Metrics**: Repeat-entity detection accuracy, midnight loitering alert precision/recall, VLM/LLM calls avoided (cost savings %), and end-to-end latency across a multi-patrol test scenario.
