#!/usr/bin/env python3
"""
Audio transcription utility using Azure OpenAI or local Whisper.

Three modes:
  local    — Runs OpenAI Whisper locally on your machine (default).
             No Azure deployment needed. Requires: pip install openai-whisper
             Supports all common audio formats. ffmpeg must be on PATH.
  whisper  — Uses the Azure OpenAI Whisper audio/transcriptions endpoint.
             Requires a Whisper model deployment in your Azure OpenAI resource.
  chat     — Encodes audio and sends it to gpt-4o-audio-preview via chat.
             Requires a gpt-4o-audio-preview deployment (NOT standard gpt-4o).

Usage:
  python transcribe.py <audio_file>
  python transcribe.py <audio_file> --language es
  python transcribe.py <audio_file> --mode local --language fr --output out.txt
  python transcribe.py <audio_file> --mode whisper --deployment my-whisper
  python transcribe.py <audio_file> --model medium   # local mode Whisper model size

Requires ffmpeg on PATH for all modes.
"""

import argparse
import base64
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from openai import AzureOpenAI

# Whisper model sizes for local mode (smallest→largest, faster→more accurate)
# tiny, base, small, medium, large, large-v2, large-v3
DEFAULT_LOCAL_MODEL = os.environ.get("WHISPER_LOCAL_MODEL", "base")

# All formats supported by local Whisper / ffmpeg
LOCAL_SUPPORTED_FORMATS = {
    ".flac", ".m4a", ".mp3", ".mp4", ".mpeg", ".mpga", ".ogg",
    ".wav", ".webm", ".aac", ".wma", ".mov",
}

# ---------------------------------------------------------------------------
# Configuration — override any value with the matching environment variable.
# ---------------------------------------------------------------------------
# --- gpt-4o (chat mode) ---
AZURE_OPENAI_ENDPOINT = os.environ.get(
    "AZURE_OPENAI_ENDPOINT",
    "yourendpoint",
)
AZURE_OPENAI_API_KEY = os.environ.get(
    "AZURE_OPENAI_API_KEY",
    "yourapikey"
)
AZURE_OPENAI_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
CHAT_DEPLOYMENT_NAME = os.environ.get("CHAT_DEPLOYMENT_NAME", "gpt-4o")

# --- Whisper (whisper mode) ---
WHISPER_ENDPOINT = os.environ.get(
    "WHISPER_ENDPOINT",
    "https://someendpoint.openai.azure.com",
)
WHISPER_API_KEY = os.environ.get(
    "WHISPER_API_KEY",
    "whisperkey",
)
WHISPER_API_VERSION = os.environ.get("WHISPER_API_VERSION", "2024-06-01")
WHISPER_DEPLOYMENT_NAME = os.environ.get("WHISPER_DEPLOYMENT_NAME", "whisper")

# Formats accepted by the Whisper audio/transcriptions endpoint
WHISPER_FORMATS = {".flac", ".m4a", ".mp3", ".mp4", ".mpeg", ".mpga", ".ogg", ".wav", ".webm"}

# Formats natively accepted by the chat input_audio content block.
# Azure OpenAI currently only accepts 'wav' and 'mp3' here.
CHAT_NATIVE_FORMATS: dict[str, str] = {
    ".mp3": "mp3",
    ".wav": "wav",
}

# Extensions that can be converted to mp3 via ffmpeg before sending.
CHAT_CONVERTIBLE_FORMATS = {".mp4", ".m4a", ".ogg", ".flac", ".webm", ".mpeg", ".mpga", ".aac"}


def _client() -> AzureOpenAI:
    """Client for chat (gpt-4o) mode."""
    return AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
    )


def _whisper_client() -> AzureOpenAI:
    """Dedicated client for the Whisper deployment (separate endpoint)."""
    return AzureOpenAI(
        azure_endpoint=WHISPER_ENDPOINT,
        api_key=WHISPER_API_KEY,
        api_version=WHISPER_API_VERSION,
    )


def transcribe_local(path: Path, language: str | None, model_name: str) -> str:
    """Transcribe using the openai-whisper package running locally."""
    try:
        import whisper  # type: ignore[import]
    except ImportError:
        raise ImportError(
            "The 'openai-whisper' package is not installed. "
            "Run: pip install openai-whisper"
        )

    suffix = path.suffix.lower()
    if suffix not in LOCAL_SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file extension '{suffix}'. "
            f"Supported: {', '.join(sorted(LOCAL_SUPPORTED_FORMATS))}"
        )

    print(f"Loading Whisper model '{model_name}' …", file=sys.stderr)
    model = whisper.load_model(model_name)

    options: dict = {"fp16": False}
    if language:
        options["language"] = language

    result = model.transcribe(str(path), **options)
    return result["text"].strip()


def transcribe_whisper(
    path: Path,
    language: str | None,
    deployment: str,
    client: AzureOpenAI,
) -> str:
    """Use the dedicated Whisper audio/transcriptions endpoint."""
    suffix = path.suffix.lower()
    if suffix not in WHISPER_FORMATS:
        raise ValueError(
            f"Unsupported file extension '{suffix}' for whisper mode. "
            f"Supported: {', '.join(sorted(WHISPER_FORMATS))}"
        )

    kwargs: dict = {"model": deployment, "response_format": "text"}
    if language:
        kwargs["language"] = language

    with open(path, "rb") as audio_file:
        kwargs["file"] = audio_file
        result = client.audio.transcriptions.create(**kwargs)

    return result if isinstance(result, str) else result.text


def _convert_to_mp3(src: Path) -> Path:
    """Convert *src* to a temporary mp3 file using ffmpeg. Caller must delete it."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is required to convert this file format but was not found on PATH. "
            "Install ffmpeg (https://ffmpeg.org/download.html) and try again."
        )
    tmp = Path(tempfile.mktemp(suffix=".mp3"))
    cmd = ["ffmpeg", "-y", "-i", str(src), "-vn", "-ar", "16000", "-ac", "1", "-b:a", "64k", str(tmp)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed:\n{result.stderr.strip()}")
    return tmp


def transcribe_chat(
    path: Path,
    language: str | None,
    deployment: str,
    client: AzureOpenAI,
) -> str:
    """Encode audio as base64 and transcribe via chat completions (gpt-4o audio)."""
    suffix = path.suffix.lower()
    tmp_path: Path | None = None

    if suffix in CHAT_NATIVE_FORMATS:
        audio_format = CHAT_NATIVE_FORMATS[suffix]
        audio_bytes = path.read_bytes()
    elif suffix in CHAT_CONVERTIBLE_FORMATS:
        print(f"Converting '{path.name}' to mp3 via ffmpeg …", file=sys.stderr)
        tmp_path = _convert_to_mp3(path)
        audio_format = "mp3"
        audio_bytes = tmp_path.read_bytes()
    else:
        supported = ', '.join(sorted(CHAT_NATIVE_FORMATS) | sorted(CHAT_CONVERTIBLE_FORMATS))
        raise ValueError(
            f"Unsupported file extension '{suffix}' for chat mode. "
            f"Supported (natively or via ffmpeg): {supported}."
        )

    try:
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        lang_hint = f" The spoken language is '{language}'." if language else ""
        prompt = (
            "Transcribe the following audio accurately. "
            "Return only the transcription text, with no commentary or metadata."
            + lang_hint
        )

        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": audio_b64, "format": audio_format},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        return response.choices[0].message.content or ""
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()


def transcribe(
    audio_path: str,
    language: str | None = None,
    deployment: str | None = None,
    mode: str = "whisper",
    local_model: str = DEFAULT_LOCAL_MODEL,
) -> str:
    """
    Transcribe an audio file and return the transcript as a string.

    Parameters
    ----------
    audio_path : str
        Path to the audio file.
    language : str | None
        ISO-639-1 language code (e.g. "en", "fr", "es").
        When None, the model auto-detects the language.
    deployment : str | None
        Azure deployment name (whisper/chat modes only).
    mode : str
        "whisper" — Azure OpenAI Whisper audio/transcriptions endpoint (default).
        "local"   — openai-whisper running locally (no Azure needed).
        "chat"    — Azure OpenAI gpt-4o-audio-preview chat completions.
    local_model : str
        Whisper model size for local mode: tiny/base/small/medium/large.
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if mode == "local":
        return transcribe_local(path, language, local_model)

    if mode == "whisper":
        effective_deployment = deployment or WHISPER_DEPLOYMENT_NAME
        return transcribe_whisper(path, language, effective_deployment, _whisper_client())
    elif mode == "chat":
        effective_deployment = deployment or CHAT_DEPLOYMENT_NAME
        return transcribe_chat(path, language, effective_deployment, _client())
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose 'local', 'chat', or 'whisper'.")


ANALYSIS_SYSTEM_PROMPT = """\
Eres un asistente experto en análisis de reuniones y documentos. \
Tu tarea es analizar una transcripción y responder SIEMPRE en español, \
sin importar el idioma en que esté la transcripción.

Proporciona lo siguiente en formato estructurado:

1. **Resumen ejecutivo** (3-5 oraciones que capturen la esencia de la conversación)

2. **Puntos principales** (lista con los temas o acuerdos más relevantes)

3. **Compromisos y acciones** (tareas, responsables o fechas mencionados, si los hay)

4. **Retroalimentación general** (observaciones sobre el tono, claridad, áreas de mejora o riesgos detectados)
"""


def analyze_transcript(transcript: str) -> str:
    """
    Send the transcript to GPT-4o and return a structured analysis in Spanish.
    Uses the AZURE_OPENAI_ENDPOINT / CHAT_DEPLOYMENT_NAME configuration.
    """
    client = _client()
    response = client.chat.completions.create(
        model=CHAT_DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Analiza la siguiente transcripción:\n\n{transcript}",
            },
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content or ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe audio files using Azure OpenAI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  local   (default) Runs Whisper locally. No Azure deployment needed.
                    Install with: pip install openai-whisper
                    Use --model to choose accuracy vs speed (default: base).
  whisper           Azure OpenAI Whisper endpoint. Requires a Whisper deployment.
  chat              Azure OpenAI chat with audio. Requires gpt-4o-audio-preview.

Examples:
  python transcribe.py interview.mp3
  python transcribe.py meeting.wav  --language en
  python transcribe.py video.mp4    --language es --output transcript.txt
  python transcribe.py audio.mp3    --mode local --model medium
  python transcribe.py audio.mp3    --mode whisper --deployment my-whisper

Language codes (ISO-639-1 — not exhaustive):
  af, ar, az, be, bg, bs, ca, cs, cy, da, de, el, en, es, et, fa, fi,
  fr, gl, he, hi, hr, hu, hy, id, is, it, ja, kk, ko, lt, lv, mi, mk,
  mr, ms, nl, no, pl, pt, ro, ru, sk, sl, sq, sr, sv, sw, ta, th, tl,
  tr, uk, ur, vi, zh
        """,
    )

    parser.add_argument("audio_file", help="Path to the audio file to transcribe.")
    parser.add_argument(
        "--language", "-l",
        default=None,
        metavar="LANG",
        help="ISO-639-1 language code (e.g. 'en', 'fr'). Omit to auto-detect.",
    )
    parser.add_argument(
        "--mode", "-m",
        default="whisper",
        choices=["local", "chat", "whisper"],
        help="Transcription mode: 'whisper' (default, Azure), 'local' (on-device), or 'chat' (Azure gpt-4o-audio-preview).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_LOCAL_MODEL,
        metavar="SIZE",
        help=(
            f"Whisper model size for local mode: tiny, base, small, medium, large "
            f"(default: '{DEFAULT_LOCAL_MODEL}'). Larger = more accurate but slower."
        ),
    )
    parser.add_argument(
        "--deployment", "-d",
        default=None,
        metavar="NAME",
        help=(
            f"Azure deployment name (default: '{CHAT_DEPLOYMENT_NAME}' for chat mode, "
            f"'{WHISPER_DEPLOYMENT_NAME}' for whisper mode)."
        ),
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        metavar="FILE",
        help="Write the transcript to this file instead of printing to stdout.",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        default=False,
        help="Skip the post-transcription analysis step (main points + feedback in Spanish).",
    )
    parser.add_argument(
        "--analysis-output",
        default=None,
        metavar="FILE",
        help="Write the Spanish analysis to this file instead of printing to stdout.",
    )

    args = parser.parse_args()

    print(f"Transcribing : {args.audio_file}", file=sys.stderr)
    print(f"Mode         : {args.mode}", file=sys.stderr)
    if args.mode == "local":
        print(f"Whisper model: {args.model}", file=sys.stderr)
    else:
        effective_deployment = args.deployment or (
            CHAT_DEPLOYMENT_NAME if args.mode == "chat" else WHISPER_DEPLOYMENT_NAME
        )
        print(f"Deployment   : {effective_deployment}", file=sys.stderr)
    if args.language:
        print(f"Language     : {args.language}", file=sys.stderr)

    try:
        transcript = transcribe(args.audio_file, args.language, args.deployment, args.mode, args.model)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"Transcription failed: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        Path(args.output).write_text(transcript, encoding="utf-8")
        print(f"Transcript saved to: {args.output}", file=sys.stderr)
    else:
        print(transcript)

    if not args.no_analyze:
        print("\nAnalizando transcripción …", file=sys.stderr)
        try:
            analysis = analyze_transcript(transcript)
        except Exception as exc:  # noqa: BLE001
            print(f"Analysis failed: {exc}", file=sys.stderr)
            sys.exit(1)

        print("", file=sys.stderr)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        analysis_path = Path(args.analysis_output) if args.analysis_output else Path(f"feedback_{timestamp}.txt")
        analysis_path.write_text(analysis, encoding="utf-8")
        print(f"Analysis saved to: {analysis_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
