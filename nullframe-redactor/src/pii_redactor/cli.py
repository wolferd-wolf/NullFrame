from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .pipeline import run_pipeline

app = typer.Typer(add_completion=False, no_args_is_help=True, help="NullFrame redactor CLI (CPU-only).")
console = Console()


@app.callback()
def _root() -> None:
    """CPU-only PII redaction tools."""
    return


@app.command()
def redact(
    input: Path = typer.Option(..., "--input", "-i", exists=True, readable=True, help="Input video path."),
    output_dir: Path = typer.Option(Path("out"), "--output-dir", "-o", help="Directory for outputs."),
    blur_mode: str = typer.Option("gaussian", "--blur-mode", help="gaussian|pixelate"),
    frame_skip: int = typer.Option(1, "--frame-skip", min=1, help="Detect every Nth frame; interpolate between keyframes."),
    models_dir: Path = typer.Option(Path(__file__).resolve().parents[2] / "models", "--models-dir", help="Directory containing ONNX models."),
    conf_auto: float = typer.Option(0.72, "--conf-auto", help="Confidence >= this is auto_redacted (PII)."),
    conf_low: float = typer.Option(0.30, "--conf-low", help="Base confidence floor for context detections (face floor=0.65, plate floor=0.50)."),
    motion_blur_threshold: float = typer.Option(60.0, "--motion-blur-threshold", help="Laplacian variance below this flags motion_blur."),
) -> None:
    """Redact PII (faces, screens, vehicles/plates) from a video."""
    if blur_mode not in ("gaussian", "pixelate"):
        raise typer.BadParameter("blur-mode must be 'gaussian' or 'pixelate'")
    result = run_pipeline(
        input_video=input,
        output_dir=output_dir,
        models_dir=models_dir,
        blur_mode=blur_mode,  # type: ignore[arg-type]
        frame_skip=frame_skip,
        conf_low=conf_low,
        conf_auto=conf_auto,
        motion_blur_threshold=motion_blur_threshold,
    )

    table = Table(title="PII Redaction Result")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Input", str(input))
    table.add_row("Resolution", f"{_video_resolution(result)}")
    table.add_row("Frames (processed/total)", f"{result.frames_processed}/{result.total_frames}")
    fps = result.frames_processed / result.elapsed_sec if result.elapsed_sec > 0 else 0.0
    table.add_row("Processed FPS", f"{fps:.2f}")
    table.add_row("Elapsed (s)", f"{result.elapsed_sec:.2f}")
    table.add_row("Peak RAM (MB)", f"{result.peak_rss_mb:.1f}" if result.peak_rss_mb is not None else "n/a")
    table.add_row("Auto-redacted detections", str(result.summary.get("auto_redacted", 0)))
    table.add_row("Needs-QA detections", str(result.summary.get("needs_qa", 0)))
    table.add_row("Frames needing QA", str(result.summary.get("frames_needing_qa", 0)))
    table.add_row("Output video", str(result.output_video))
    table.add_row("QA JSON", str(result.qa_json))
    console.print(table)


def _video_resolution(result) -> str:
    import json

    data = json.loads(result.qa_json.read_text())
    vm = data["video_metadata"]
    return f"{vm['width']}x{vm['height']}"


def main() -> None:
    app()


if __name__ == "__main__":
    main()
