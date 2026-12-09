import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import httpx

try:
    from pythainlp.tokenize import word_tokenize as thai_word_tokenize
except Exception:
    thai_word_tokenize = None

FONTS_DIR = Path(tempfile.gettempdir()) / "reels_fonts"
FONT_FILE = FONTS_DIR / "IBMPlexSansThai-Bold.ttf"
FONT_URL = "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/ibmplexsansthai/IBMPlexSansThai-Bold.ttf"


def ensure_thai_font() -> Path:
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    if not FONT_FILE.exists() or FONT_FILE.stat().st_size < 10_000:
        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            resp = client.get(FONT_URL)
            resp.raise_for_status()
            FONT_FILE.write_bytes(resp.content)
    return FONT_FILE


def download_file(url: str, dest: Path) -> Path:
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        resp = client.get(url, headers={"User-Agent": "ai-reels-github-ffmpeg/1.0"})
        if resp.status_code >= 400:
            raise RuntimeError(f"Failed to download {url} (HTTP {resp.status_code})")
        ctype = resp.headers.get("content-type", "").lower()
        data = resp.content
        if len(data) < 100:
            raise RuntimeError(f"Downloaded file too small ({len(data)} bytes) from {url}")
        if "text/html" in ctype:
            raise RuntimeError(
                f"URL {url} returned HTML instead of media (verify Google Drive sharing: Anyone with link -> Viewer)"
            )
        dest.write_bytes(data)
    return dest


def get_audio_duration(audio_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        text=True,
    ).strip()
    dur = float(out)
    if dur <= 0:
        raise RuntimeError(f"Invalid audio duration: {dur}")
    return dur


def format_ass_time(seconds: float) -> str:
    s = max(0.0, seconds)
    hours = int(s // 3600)
    mins = int((s % 3600) // 60)
    secs = int(s % 60)
    cs = min(99, round((s - int(s)) * 100))
    return f"{hours}:{mins:02d}:{secs:02d}.{cs:02d}"


def segment_thai_chunks(text: str, max_chars: int = 22) -> List[str]:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []

    if thai_word_tokenize is not None:
        words = thai_word_tokenize(cleaned, engine="newmm", keep_whitespace=True)
    else:
        words = cleaned.split(" ")

    chunks: List[str] = []
    current = ""

    for token in words:
        candidate = current + token
        is_break = bool(re.match(r"^[.!?\n…]+$", token.strip()))

        if current.strip() and len(candidate.strip()) > max_chars:
            chunks.append(current.strip())
            current = token.lstrip()
        else:
            current = candidate

        if is_break and len(current.strip()) >= 8:
            chunks.append(current.strip())
            current = ""

    if current.strip():
        chunks.append(current.strip())

    # Merge tiny trailing fragment (< 6 chars) into previous chunk
    if len(chunks) >= 2 and len(chunks[-1]) < 6:
        last = chunks.pop()
        chunks[-1] = f"{chunks[-1]}{last}"

    return chunks


def escape_ass_text(text: str) -> str:
    return (
        (text or "")
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\r\n", " ")
        .replace("\n", " ")
    )


def build_ass_subtitles(scene_timings: list, max_chars: int = 22) -> str:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,IBM Plex Sans Thai,42,&H00FFFFFF,&H004DE4FF,&H00000000,&H99000000,-1,0,0,0,100,100,0.5,0,1,3.5,2.5,2,36,36,220,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for scene in scene_timings:
        chunks = segment_thai_chunks(scene["narration"], max_chars)
        if not chunks:
            continue
        total_len = sum(max(1, len(c)) for c in chunks)
        t = scene["start_time"]
        for i, chunk in enumerate(chunks):
            share = (max(1, len(chunk)) / total_len) * scene["duration"]
            start = t
            end = scene["start_time"] + scene["duration"] if i == len(chunks) - 1 else t + share
            t = end
            override = "{\\fs34}" if len(chunk) > 26 else ("{\\fs38}" if len(chunk) > 21 else "")
            lines.append(
                f"Dialogue: 0,{format_ass_time(start)},{format_ass_time(end)},Default,,0,0,0,,{override}{escape_ass_text(chunk)}"
            )
    return header + "\n".join(lines) + "\n"


def render_scene_clip(image_path: Path, clip_path: Path, duration: float, idx: int) -> None:
    # Normalize any input format (WebP, JPEG, PNG, AVIF) to PNG so ffmpeg -loop 1 always works reliably
    norm_path = image_path.with_suffix(".png")
    conv = subprocess.run(
        ["ffmpeg", "-y", "-i", str(image_path), "-frames:v", "1", str(norm_path)],
        capture_output=True,
        text=True,
    )
    if conv.returncode != 0 or not norm_path.exists():
        raise RuntimeError(f"Scene {idx + 1} image decode failed:\n{conv.stderr[-800:]}")

    fps = 25
    frames = max(25, round(duration * fps))
    zoom_expr = (
        "min(zoom+0.00055,1.10)"
        if idx % 2 == 0
        else "if(eq(on,1),1.10,max(zoom-0.00055,1.0))"
    )
    vf = ",".join(
        [
            "scale=1080:1920:force_original_aspect_ratio=increase",
            "crop=1080:1920",
            f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=720x1280:fps={fps}",
            "format=yuv420p",
        ]
    )
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1",
        "-i", str(norm_path),
        "-vf", vf,
        "-t", f"{duration:.3f}",
        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-an",
        str(clip_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Scene {idx + 1} FFmpeg failed:\n{res.stderr[-1200:]}")


def main() -> None:
    job_id = os.environ.get("JOB_ID", "").strip()
    payload_b64 = os.environ.get("PAYLOAD_B64", "").strip()

    if not job_id or not payload_b64:
        raise RuntimeError("JOB_ID and PAYLOAD_B64 environment variables are required.")

    # Sanitize job_id for safe filename
    safe_job_id = re.sub(r"[^A-Za-z0-9_-]", "_", job_id)
    payload = json.loads(base64.b64decode(payload_b64).decode("utf-8"))

    voiceover_url = payload.get("voiceover_url", "").strip()
    scenes = payload.get("scenes") or []
    sub_opts = payload.get("subtitle_options") or {}

    if not voiceover_url or not scenes:
        raise RuntimeError("Payload must include voiceover_url and non-empty scenes[].")

    ensure_thai_font()
    work_dir = Path(tempfile.gettempdir()) / f"reels_{safe_job_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path.cwd() / f"reels_{safe_job_id}.mp4"

    try:
        voice_path = work_dir / "voiceover.wav"
        sorted_scenes = sorted(scenes, key=lambda s: int(s.get("scene_no") or 0))
        print(f"[{safe_job_id}] Downloading voiceover + {len(sorted_scenes)} scene images...")

        download_jobs = [(voiceover_url, voice_path)]
        for i, sc in enumerate(sorted_scenes):
            url = sc.get("image_url") or sc.get("source") or sc.get("webContentLink")
            if not url:
                raise RuntimeError(f"Scene {i + 1} missing image_url")
            download_jobs.append((url, work_dir / f"scene_{i + 1:02d}.img"))

        with ThreadPoolExecutor(max_workers=4) as pool:
            for f in [pool.submit(download_file, u, p) for u, p in download_jobs]:
                f.result()

        exact_audio_sec = get_audio_duration(voice_path)
        total_video_sec = round(exact_audio_sec + 0.6, 3)
        print(f"[{safe_job_id}] Exact audio duration: {exact_audio_sec:.2f}s -> video: {total_video_sec:.2f}s")

        weights = []
        for sc in sorted_scenes:
            if sc.get("duration") and float(sc["duration"]) > 0:
                weights.append(float(sc["duration"]))
            else:
                nar_len = len(str(sc.get("narration") or "").strip())
                weights.append(float(max(20, nar_len or 100)))
        total_weight = sum(weights)

        cursor = 0.0
        scene_timings = []
        for i, sc in enumerate(sorted_scenes):
            start_t = cursor
            is_last = i == len(sorted_scenes) - 1
            dur = max(1.5, total_video_sec - start_t) if is_last else max(2.0, (weights[i] / total_weight) * total_video_sec)
            cursor = start_t + dur
            scene_timings.append(
                {
                    "scene_no": sc.get("scene_no") or (i + 1),
                    "narration": str(sc.get("narration") or "").strip(),
                    "image_path": work_dir / f"scene_{i + 1:02d}.img",
                    "clip_path": work_dir / f"clip_{i + 1:02d}.mp4",
                    "start_time": start_t,
                    "duration": dur,
                }
            )

        print(f"[{safe_job_id}] Rendering {len(scene_timings)} Ken Burns clips...")
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(render_scene_clip, s["image_path"], s["clip_path"], s["duration"], idx)
                for idx, s in enumerate(scene_timings)
            ]
            for f in futs:
                f.result()

        concat_path = work_dir / "concat.txt"
        concat_lines = [
            f"file '{str(s['clip_path']).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for s in scene_timings
        ]
        concat_path.write_text("\n".join(concat_lines), encoding="utf-8")

        subtitles_enabled = sub_opts.get("enabled", True) is not False
        max_chars = int(sub_opts.get("max_chars_per_line") or 22)
        has_narration = any(s["narration"] for s in scene_timings)

        cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_path),
            "-i", str(voice_path),
        ]

        if subtitles_enabled and has_narration:
            ass_path = work_dir / "subtitles.ass"
            ass_path.write_text(
                build_ass_subtitles(scene_timings, max_chars),
                encoding="utf-8",
            )
            esc_ass = str(ass_path).replace("\\", "/").replace(":", "\\:")
            esc_fonts = str(FONTS_DIR).replace("\\", "/").replace(":", "\\:")
            cmd += ["-vf", f"ass='{esc_ass}':fontsdir='{esc_fonts}'"]

        cmd += [
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-ar", "44100",
            "-t", f"{total_video_sec:.3f}",
            "-movflags", "+faststart",
            str(output_path),
        ]

        print(f"[{safe_job_id}] Merging audio + Thai subtitles into {output_path.name}...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Final FFmpeg merge failed:\n{res.stderr[-1500:]}")

        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"[{safe_job_id}] Done! Output: {output_path.name} ({size_mb:.2f} MB)")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
