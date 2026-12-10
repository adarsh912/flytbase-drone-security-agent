"""FastAPI entrypoint for the FlytBase Drone Security Analyst Agent."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent import (
    analyze_frames,
    analyze_uploaded_image_free_cv,
    answer_followup_question,
    check_ollama_available,
    run_benchmark,
)
from app.frame_renderer import render_frame_png
from app.index_store import FrameIndexStore
from app.models import (
    AnalyzedFrame,
    AskRequest,
    AskResponse,
    DynamicFrameRequest,
    ExperimentComparison,
    FrameInput,
    PatrolSummary,
    RunScenarioRequest,
    Telemetry,
)
from app.scenarios import SCENARIOS, build_scenario_frames, list_scenarios


BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_DIR = Path(os.getenv("FLYTBASE_DATA_DIR", str(ROOT_DIR / "data")))
FRAMES_DIR = DATA_DIR / "frames"
UPLOADS_DIR = FRAMES_DIR / "uploads"
DB_PATH = DATA_DIR / "security_index.db"
STATIC_DIR = BASE_DIR / "static"

FRAMES_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def create_app(db_path: Path | None = None, frames_dir: Path | None = None) -> FastAPI:
    """Application factory enabling clean isolated test instances."""
    active_db = db_path or DB_PATH
    active_frames = frames_dir or FRAMES_DIR
    active_uploads = active_frames / "uploads"
    active_frames.mkdir(parents=True, exist_ok=True)
    active_uploads.mkdir(parents=True, exist_ok=True)

    store = FrameIndexStore(active_db)
    app = FastAPI(title="FlytBase Drone Security Analyst Agent", version="1.1.0")
    app.mount("/frames", StaticFiles(directory=str(active_frames)), name="frames")

    def _to_frame_inputs(summary: PatrolSummary) -> list[FrameInput]:
        return [
            FrameInput(
                frame_id=f.frame_id,
                telemetry=f.telemetry,
                scene_description=f.raw_description,
                detected_objects=f.detected_objects,
                entity_label=f.entity_label,
                lighting="night" if f.timestamp < "05:30" or f.timestamp >= "20:00" else "day",
                thermal_anomaly="THERMAL_FIRE_HAZARD" in [a.rule_triggered for a in f.alerts],
                image_url=f.image_url,
            )
            for f in summary.frames
        ]

    @app.get("/")
    def serve_dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "ollama_available": check_ollama_available(),
            "engine": "edge-triage-cv",
        }

    @app.get("/api/scenarios")
    def get_scenarios() -> list[dict]:
        return list_scenarios()

    @app.post("/api/scenarios/{scenario_id}/run", response_model=PatrolSummary)
    def run_scenario(scenario_id: str, body: RunScenarioRequest | None = None) -> PatrolSummary:
        if scenario_id not in SCENARIOS:
            raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found")
        opts = body or RunScenarioRequest()
        frames = build_scenario_frames(scenario_id, active_frames)
        summary = analyze_frames(
            scenario_id=scenario_id,
            scenario_title=SCENARIOS[scenario_id]["title"],
            frames_in=frames,
            use_local_ollama=opts.use_local_ollama,
            ollama_model=opts.ollama_model,
        )
        store.save_run(summary)
        return summary

    @app.get("/api/runs/{run_id}", response_model=PatrolSummary)
    def get_run(run_id: str) -> PatrolSummary:
        summary = store.get_run(run_id)
        if not summary:
            raise HTTPException(status_code=404, detail="Patrol run not found")
        return summary

    @app.post("/api/frames/analyze", response_model=PatrolSummary)
    def analyze_dynamic_frame(req: DynamicFrameRequest) -> PatrolSummary:
        existing = store.get_run(req.run_id) if req.run_id else None
        frames_in = _to_frame_inputs(existing) if existing else []
        next_id = max((f.frame_id for f in frames_in), default=0) + 1
        lighting = "night" if req.timestamp < "05:30" or req.timestamp >= "20:00" else "day"

        new_frame = FrameInput(
            frame_id=next_id,
            telemetry=Telemetry(
                timestamp=req.timestamp,
                zone=req.zone,
                altitude_m=req.altitude_m,
                battery_pct=req.battery_pct,
                wind_mps=req.wind_mps,
                dock_state=req.dock_state,
                motion_score=req.motion_score,
            ),
            scene_description=req.scene_description,
            detected_objects=[o.strip().lower() for o in req.detected_objects if o.strip()],
            entity_label=req.entity_label,
            lighting=lighting,
            thermal_anomaly=req.thermal_anomaly,
        )
        png_name = f"dyn_{uuid.uuid4().hex[:8]}_f{next_id:02d}.png"
        render_frame_png(new_frame, active_frames / png_name)
        new_frame.image_url = f"/frames/{png_name}"
        frames_in.append(new_frame)

        summary = analyze_frames(
            scenario_id=existing.scenario_id if existing else "custom_stream",
            scenario_title=existing.scenario_title if existing else "Custom Live Telemetry Stream",
            frames_in=frames_in,
            use_local_ollama=req.use_local_ollama,
            run_id=existing.run_id if existing else None,
        )
        store.save_run(summary)
        return summary

    @app.post("/api/frames/upload", response_model=PatrolSummary)
    async def upload_visual_frame(
        file: UploadFile = File(...),
        run_id: str | None = Form(None),
        timestamp: str = Form("00:05"),
        zone: str = Form("Main Gate"),
        altitude_m: float = Form(16.0),
        battery_pct: float = Form(85.0),
        wind_mps: float = Form(3.5),
        motion_score: float = Form(0.85),
        use_local_ollama: bool = Form(False),
    ) -> PatrolSummary:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        mime = file.content_type or "image/png"
        if not mime.startswith("image/"):
            raise HTTPException(status_code=400, detail="Only PNG/JPEG image frames are supported")

        ext = ".jpg" if "jpeg" in mime or "jpg" in mime else ".png"
        saved_name = f"upload_{uuid.uuid4().hex[:10]}{ext}"
        (active_uploads / saved_name).write_bytes(raw_bytes)

        desc, objs, entity, thermal, _ = analyze_uploaded_image_free_cv(
            raw_bytes, timestamp, zone, use_local_ollama=use_local_ollama
        )

        existing = store.get_run(run_id) if run_id else None
        frames_in = _to_frame_inputs(existing) if existing else []
        next_id = max((f.frame_id for f in frames_in), default=0) + 1
        frames_in.append(
            FrameInput(
                frame_id=next_id,
                telemetry=Telemetry(
                    timestamp=timestamp,
                    zone=zone,
                    altitude_m=altitude_m,
                    battery_pct=battery_pct,
                    wind_mps=wind_mps,
                    motion_score=motion_score,
                ),
                scene_description=desc,
                detected_objects=objs,
                entity_label=entity,
                lighting="night" if timestamp < "05:30" or timestamp >= "20:00" else "day",
                thermal_anomaly=thermal,
                image_url=f"/frames/uploads/{saved_name}",
            )
        )
        summary = analyze_frames(
            scenario_id=existing.scenario_id if existing else "uploaded_feed",
            scenario_title=existing.scenario_title if existing else "Uploaded Drone Frame Stream",
            frames_in=frames_in,
            use_local_ollama=use_local_ollama,
            run_id=existing.run_id if existing else None,
        )
        store.save_run(summary)
        return summary

    @app.get("/api/index/search", response_model=list[AnalyzedFrame])
    def search_index(
        run_id: str | None = None,
        q: str | None = None,
        object: str | None = None,
        zone: str | None = None,
        time_from: str | None = None,
        time_to: str | None = None,
        severity: str | None = None,
    ) -> list[AnalyzedFrame]:
        return store.search_frames(
            run_id=run_id,
            q=q,
            object_filter=object,
            zone=zone,
            time_from=time_from,
            time_to=time_to,
            severity=severity,
        )

    @app.post("/api/qa", response_model=AskResponse)
    def ask_followup(req: AskRequest) -> AskResponse:
        summary = store.get_run(req.run_id)
        if not summary:
            raise HTTPException(status_code=404, detail="Patrol run not found")
        return answer_followup_question(summary, req.question, use_local_ollama=req.use_local_ollama)

    @app.post("/api/experiments/benchmark", response_model=ExperimentComparison)
    def benchmark(scenario_id: str = "patrol_24h") -> ExperimentComparison:
        if scenario_id not in SCENARIOS:
            raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found")
        return run_benchmark(active_frames, scenario_id=scenario_id)

    @app.post("/api/selftest")
    def run_self_tests() -> dict:
        """Run deterministic behavioral checks directly from the dashboard."""
        frames = build_scenario_frames("patrol_24h", active_frames)
        res = analyze_frames(
            "patrol_24h", SCENARIOS["patrol_24h"]["title"], frames, use_local_ollama=False
        )
        store.save_run(res)
        truck_hits = store.search_frames(run_id=res.run_id, object_filter="truck")
        midnight_alerts = [
            a for a in res.alerts if a.timestamp <= "00:05" and a.severity in ("HIGH", "CRITICAL")
        ]
        checks = [
            {
                "name": "Truck logged & indexed correctly",
                "passed": any("Ford F150" in f.log_entry for f in truck_hits),
                "detail": f"{len(truck_hits)} truck/van frames matched query 'truck'",
            },
            {
                "name": "Midnight loitering alert raised",
                "passed": any(a.rule_triggered == "AFTER_HOURS_LOITERING" for a in midnight_alerts),
                "detail": f"{len(midnight_alerts)} midnight alerts triggered at Main Gate",
            },
            {
                "name": "Cross-frame repeat entity memory ('Blue Ford F150' 2x)",
                "passed": any("Blue Ford F150" in r for r in res.repeat_entities),
                "detail": ", ".join(res.repeat_entities) or "none",
            },
            {
                "name": "Tier-1 Edge Triage reduces heavy inferences",
                "passed": res.edge_skipped_frames >= 4 and res.compute_savings_pct > 30.0,
                "detail": f"{res.edge_skipped_frames}/{res.total_frames} routine frames skipped ({res.compute_savings_pct}% saved)",
            },
            {
                "name": "Follow-up Q&A grounded citation check",
                "passed": bool(answer_followup_question(res, "What objects were in the video?", use_local_ollama=False).cited_frames),
                "detail": "Follow-up Q&A returned cited frame IDs",
            },
        ]
        return {
            "all_passed": all(c["passed"] for c in checks),
            "passed_count": sum(1 for c in checks if c["passed"]),
            "total_count": len(checks),
            "checks": checks,
        }

    return app


app = create_app()
