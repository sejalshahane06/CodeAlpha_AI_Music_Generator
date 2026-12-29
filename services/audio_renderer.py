"""FluidSynth WAV audio rendering with automatic discovery and graceful fallback."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from services.config import ASSETS_DIR, PROJECT_ROOT


@dataclass(frozen=True)
class AudioRenderResult:
    """Outcome of attempting to synthesize MIDI bytes into WAV audio."""

    available: bool
    wav_bytes: Optional[bytes]
    engine: Optional[str]
    message: str


_TOOLS_DIR = PROJECT_ROOT / "tools"

_COMMON_FLUIDSYNTH_PATHS = (
    "C:/ProgramData/chocolatey/bin/fluidsynth.exe",
    "C:/Program Files/FluidSynth/bin/fluidsynth.exe",
    "C:/Program Files (x86)/FluidSynth/bin/fluidsynth.exe",
    "C:/tools/fluidsynth/bin/fluidsynth.exe",
    "/usr/bin/fluidsynth",
    "/usr/local/bin/fluidsynth",
    "/opt/homebrew/bin/fluidsynth",
)

_COMMON_SOUNDFONT_PATHS = (
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default-GM.sf2",
    "/usr/share/soundfonts/default.sf2",
    "/usr/local/share/soundfonts/FluidR3_GM.sf2",
    "C:/soundfonts/FluidR3_GM.sf2",
    "C:/Program Files/FluidSynth/share/soundfonts/FluidR3_GM.sf2",
)


def find_fluidsynth() -> Optional[Path]:
    """Locate the FluidSynth executable via env var, PATH, project-local tools/, or OS defaults."""
    env_bin = os.environ.get("FLUIDSYNTH_PATH")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)

    which_bin = shutil.which("fluidsynth")
    if which_bin:
        return Path(which_bin)

    local_fs_dir = _TOOLS_DIR / "fluidsynth"
    if local_fs_dir.is_dir():
        for exe_name in ("fluidsynth.exe", "fluidsynth"):
            matches = sorted(local_fs_dir.rglob(exe_name))
            for match in matches:
                if match.is_file():
                    return match

    for path_str in _COMMON_FLUIDSYNTH_PATHS:
        candidate = Path(path_str)
        if candidate.is_file():
            return candidate

    return None


def find_soundfont() -> Optional[Path]:
    """Locate a usable `.sf2` SoundFont via env var, assets/, tools/, pretty_midi, or OS defaults."""
    env_sf2 = os.environ.get("SOUNDFONT_PATH")
    if env_sf2 and Path(env_sf2).is_file():
        return Path(env_sf2)

    if ASSETS_DIR.is_dir():
        for candidate in sorted(ASSETS_DIR.glob("*.sf2")):
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate

    local_sf_dir = _TOOLS_DIR / "soundfonts"
    if local_sf_dir.is_dir():
        for candidate in sorted(local_sf_dir.glob("*.sf2")):
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate

    # Automatically reuse pretty_midi's bundled TimGM6mb.sf2 when available
    try:
        import pretty_midi

        bundled = Path(pretty_midi.__file__).resolve().parent / "TimGM6mb.sf2"
        if bundled.is_file() and bundled.stat().st_size > 0:
            return bundled
    except Exception:
        pass

    for path_str in _COMMON_SOUNDFONT_PATHS:
        candidate = Path(path_str)
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate

    return None


def get_audio_backend_status() -> AudioRenderResult:
    """Check whether FluidSynth audio rendering is ready in this environment."""
    fluidsynth_bin = find_fluidsynth()
    soundfont = find_soundfont()

    if fluidsynth_bin and soundfont:
        return AudioRenderResult(
            available=True,
            wav_bytes=None,
            engine=f"FluidSynth ({soundfont.name})",
            message=f"Ready to render WAV audio using `{soundfont.name}`.",
        )

    missing_parts = []
    if not fluidsynth_bin:
        missing_parts.append("the `fluidsynth` binary")
    if not soundfont:
        missing_parts.append("a General MIDI SoundFont (`.sf2`) file")

    return AudioRenderResult(
        available=False,
        wav_bytes=None,
        engine=None,
        message=(
            f"WAV audio rendering requires {' and '.join(missing_parts)}. "
            "MIDI generation and download still work fully without it."
        ),
    )


def render_midi_to_wav(midi_bytes: bytes, sample_rate: int = 44100) -> AudioRenderResult:
    """Render MIDI bytes to WAV bytes using FluidSynth when available."""
    if not midi_bytes:
        return AudioRenderResult(
            available=False,
            wav_bytes=None,
            engine=None,
            message="No MIDI data provided for audio rendering.",
        )

    fluidsynth_bin = find_fluidsynth()
    soundfont = find_soundfont()
    if not fluidsynth_bin or not soundfont:
        return get_audio_backend_status()

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            midi_path = tmp_path / "input.mid"
            wav_path = tmp_path / "output.wav"
            midi_path.write_bytes(midi_bytes)

            cmd = [
                str(fluidsynth_bin),
                "-ni",
                "-q",
                "-g",
                "0.8",
                "-T",
                "wav",
                "-F",
                str(wav_path),
                "-r",
                str(int(sample_rate)),
                str(soundfont),
                str(midi_path),
            ]
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )

            if completed.returncode != 0 or not wav_path.is_file():
                stderr_preview = (completed.stderr or completed.stdout or "").strip()[:300]
                return AudioRenderResult(
                    available=False,
                    wav_bytes=None,
                    engine=f"FluidSynth ({soundfont.name})",
                    message=f"FluidSynth failed to render audio: {stderr_preview or 'unknown error'}",
                )

            wav_bytes = wav_path.read_bytes()
            if len(wav_bytes) <= 44 or not wav_bytes.startswith(b"RIFF") or wav_bytes[8:12] != b"WAVE":
                return AudioRenderResult(
                    available=False,
                    wav_bytes=None,
                    engine=f"FluidSynth ({soundfont.name})",
                    message="FluidSynth did not produce a valid WAV audio file.",
                )

            return AudioRenderResult(
                available=True,
                wav_bytes=wav_bytes,
                engine=f"FluidSynth ({soundfont.name})",
                message="WAV audio rendered successfully.",
            )
    except Exception as exc:
        return AudioRenderResult(
            available=False,
            wav_bytes=None,
            engine="FluidSynth",
            message=f"Audio rendering encountered an error: {exc}",
        )
