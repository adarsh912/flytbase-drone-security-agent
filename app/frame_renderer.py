"""Generates realistic synthetic aerial drone surveillance PNG frames with HUD overlays."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from app.models import FrameInput


WIDTH, HEIGHT = 640, 360

PALETTES = {
    "day": {
        "bg": (38, 52, 44),
        "road": (72, 76, 82),
        "structure": (96, 102, 112),
        "accent": (185, 225, 195),
        "hud_bg": (10, 18, 24),
    },
    "dusk": {
        "bg": (28, 32, 48),
        "road": (54, 58, 70),
        "structure": (74, 78, 94),
        "accent": (245, 185, 110),
        "hud_bg": (12, 14, 24),
    },
    "night": {
        "bg": (10, 22, 18),
        "road": (24, 38, 34),
        "structure": (32, 52, 44),
        "accent": (90, 255, 170),
        "hud_bg": (4, 12, 10),
    },
}


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_zone_layout(draw: ImageDraw.ImageDraw, zone: str, pal: dict) -> None:
    """Draw distinct top-down aerial geometry per property zone."""
    road = pal["road"]
    struct = pal["structure"]
    z = zone.lower()

    if "gate" in z:
        draw.rectangle([0, 130, WIDTH, 235], fill=road)
        draw.rectangle([280, 105, 360, 135], fill=struct)
        draw.rectangle([280, 230, 360, 260], fill=struct)
        draw.line([(320, 135), (320, 230)], fill=(230, 190, 60), width=4)
    elif "garage" in z:
        draw.rectangle([80, 60, 560, 270], fill=struct)
        draw.rectangle([120, 220, 520, 360], fill=road)
        for x in (170, 290, 410):
            draw.rectangle([x, 85, x + 75, 200], outline=(160, 170, 180), width=2)
    elif "dock" in z or "warehouse" in z:
        draw.rectangle([40, 50, 420, 250], fill=struct)
        draw.rectangle([420, 50, 620, 320], fill=road)
        for y in (80, 145, 210):
            draw.rectangle([405, y, 435, y + 35], fill=(140, 145, 150))
    else:
        # Perimeter / solar / fence
        draw.rectangle([45, 55, WIDTH - 45, HEIGHT - 55], outline=(110, 130, 120), width=3)
        for x in range(80, 540, 95):
            draw.rectangle([x, 110, x + 65, 210], fill=(35, 65, 95), outline=(90, 135, 175), width=2)


def _draw_entities(draw: ImageDraw.ImageDraw, frame: FrameInput, font: ImageFont.ImageFont) -> None:
    """Render detected vehicles, people, and thermal anomalies with bounding boxes."""
    objs = [o.lower() for o in frame.detected_objects]
    desc = frame.scene_description.lower()

    if any(k in objs or k in desc for k in ("truck", "ford", "f150", "van", "sedan", "vehicle", "car")):
        if "blue" in desc:
            body = (45, 110, 215)
        elif "white" in desc:
            body = (225, 230, 236)
        elif "red" in desc:
            body = (195, 55, 55)
        else:
            body = (140, 150, 165)

        vx, vy = 225, 155
        vw = 128 if any(k in desc for k in ("truck", "f150", "van")) else 104
        vh = 56
        draw.rounded_rectangle([vx, vy, vx + vw, vy + vh], radius=8, fill=body, outline=(255, 255, 255), width=2)
        draw.rectangle([vx + vw - 36, vy + 8, vx + vw - 14, vy + vh - 8], fill=(160, 210, 240))
        label = frame.entity_label or "VEHICLE"
        draw.rectangle([vx - 4, vy - 20, vx + len(label) * 7 + 14, vy - 2], fill=(20, 130, 210))
        draw.text((vx + 2, vy - 18), label.upper(), fill=(255, 255, 255), font=font)
        draw.rectangle([vx - 4, vy - 2, vx + vw + 4, vy + vh + 4], outline=(60, 220, 255), width=2)

    if any(k in objs or k in desc for k in ("person", "intruder", "loiter")):
        px, py = 335, 195
        draw.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(255, 195, 95), outline=(255, 70, 70), width=2)
        draw.rectangle([px - 22, py - 22, px + 22, py + 22], outline=(255, 75, 75), width=2)
        tag = "PERSON [TRACKED]"
        draw.rectangle([px - 22, py - 40, px + 95, py - 22], fill=(195, 35, 35))
        draw.text((px - 18, py - 38), tag, fill=(255, 255, 255), font=font)

    if frame.thermal_anomaly or "smoke" in desc or "fire" in desc or "thermal" in desc:
        cx, cy = 190, 135
        for r, col in ((42, (220, 70, 20)), (26, (255, 145, 30)), (12, (255, 240, 120))):
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        draw.rectangle([cx - 48, cy - 62, cx + 82, cy - 44], fill=(200, 40, 20))
        draw.text((cx - 44, cy - 60), "THERMAL SPIKE 94C", fill=(255, 255, 255), font=font)


def render_frame_png(frame: FrameInput, out_path: Path) -> Path:
    """Render a synthetic aerial surveillance frame PNG with MAVLink telemetry HUD."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal = PALETTES.get(frame.lighting, PALETTES["day"])
    img = Image.new("RGB", (WIDTH, HEIGHT), pal["bg"])
    draw = ImageDraw.Draw(img)
    font_sm = _load_font(12)
    font_xs = _load_font(11)

    grid_color = (pal["bg"][0] + 10, pal["bg"][1] + 10, pal["bg"][2] + 10)
    for gx in range(0, WIDTH, 64):
        draw.line([(gx, 32), (gx, HEIGHT - 30)], fill=grid_color, width=1)
    for gy in range(32, HEIGHT - 30, 64):
        draw.line([(0, gy), (WIDTH, gy)], fill=grid_color, width=1)

    _draw_zone_layout(draw, frame.telemetry.zone, pal)
    _draw_entities(draw, frame, font_xs)

    # Center crosshair
    cx, cy = WIDTH // 2, HEIGHT // 2
    draw.line([(cx - 14, cy), (cx - 5, cy)], fill=pal["accent"], width=1)
    draw.line([(cx + 5, cy), (cx + 14, cy)], fill=pal["accent"], width=1)
    draw.line([(cx, cy - 14), (cx, cy - 5)], fill=pal["accent"], width=1)
    draw.line([(cx, cy + 5), (cx, cy + 14)], fill=pal["accent"], width=1)

    # Top telemetry HUD bar
    draw.rectangle([0, 0, WIDTH, 30], fill=pal["hud_bg"])
    top_hud = (
        f"FLYTBASE DOCK-01 | FRM #{frame.frame_id:02d} | {frame.telemetry.timestamp} | "
        f"ZONE: {frame.telemetry.zone.upper()} | {frame.lighting.upper()}"
    )
    draw.text((10, 8), top_hud, fill=pal["accent"], font=font_sm)

    # Bottom telemetry HUD bar
    draw.rectangle([0, HEIGHT - 28, WIDTH, HEIGHT], fill=pal["hud_bg"])
    bot_hud = (
        f"GPS {frame.telemetry.lat:.4f},{frame.telemetry.lon:.4f} | "
        f"ALT {frame.telemetry.altitude_m:.1f}m | BAT {frame.telemetry.battery_pct:.0f}% | "
        f"WIND {frame.telemetry.wind_mps:.1f}m/s | MOT {frame.telemetry.motion_score:.2f}"
    )
    draw.text((10, HEIGHT - 21), bot_hud, fill=(210, 225, 235), font=font_xs)

    img.save(out_path, format="PNG")
    return out_path
