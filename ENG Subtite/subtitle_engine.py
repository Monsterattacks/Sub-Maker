import argparse
import json
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path


def run(cmd):
    print("\n>", subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    subprocess.run([str(x) for x in cmd], check=True)


def get_paths(lang):
    root = Path.home() / "AppData/Roaming/Subtitle Edit/SpeechToText"
    exe = root / "WhisperX/whisperx-standalone.exe"
    model = root / "Purfview-Faster-Whisper-XXL/_models" / (
        "faster-whisper-small.en" if lang == "en" else "faster-whisper-small"
    )
    if not exe.is_file():
        raise FileNotFoundError(f"WhisperX not found: {exe}")
    if not (model / "model.bin").is_file():
        raise FileNotFoundError(f"Model not found: {model}")
    return exe, model


def ts(t):
    cs = round(max(0, t) * 100)
    h, r = divmod(cs, 360000)
    m, r = divmod(r, 6000)
    s, c = divmod(r, 100)
    return f"{h}:{m:02}:{s:02}.{c:02}"


def word_text(w):
    return str(w.get("word", "")).strip()


def group_words(words, max_words, max_chars, max_gap):
    """Build phrase captions from aligned words, respecting timing and punctuation."""
    del max_chars  # Character count is not a suitable phrase boundary.
    tokens = [w for w in words if "start" in w and "end" in w and word_text(w)]
    groups, current = [], []
    max_duration = 4.0
    min_duration = 0.75
    sentence_end = re.compile(r'[.!?]["\')\]]*$')
    clause_end = re.compile(r'[,;:]["\')\]]*$')

    for w in tokens:
        if current:
            prev = current[-1]
            gap = float(w["start"]) - float(prev["end"])
            elapsed = float(prev["end"]) - float(current[0]["start"])
            prev_text = word_text(prev)
            hard_break = sentence_end.search(prev_text) or gap > max_gap
            full = len(current) >= max_words or elapsed >= max_duration
            # Commas/clauses create a preferred boundary once a phrase has substance.
            clause_break = clause_end.search(prev_text) and len(current) >= 3
            if hard_break or full or clause_break:
                groups.append(current)
                current = []
        current.append(w)
    if current:
        groups.append(current)

    # Join tiny fragments to the nearest adjacent phrase only when no sentence
    # boundary or long pause separates them and limits remain reasonable.
    i = 0
    while i < len(groups):
        g = groups[i]
        duration = float(g[-1]["end"]) - float(g[0]["start"])
        if len(g) >= 3 and duration >= min_duration:
            i += 1
            continue
        choices = []
        for j in (i - 1, i + 1):
            if not 0 <= j < len(groups):
                continue
            other = groups[j]
            left, right = (other, g) if j < i else (g, other)
            gap = float(right[0]["start"]) - float(left[-1]["end"])
            boundary = word_text(left[-1])
            count = len(left) + len(right)
            span = float(right[-1]["end"]) - float(left[0]["start"])
            if gap <= max_gap * 0.8 and not sentence_end.search(boundary) and count <= max_words + 2 and span <= max_duration + 0.7:
                choices.append((gap, j, left + right))
        if choices:
            _, j, merged = min(choices)
            lo, hi = sorted((i, j))
            groups[lo:hi + 1] = [merged]
            i = max(0, lo - 1)
        else:
            i += 1
    return groups


def wrap_caption(text, max_line_chars=42):
    words = text.split()
    if len(words) <= 1 or len(text) <= max_line_chars:
        return text

    # Score all word-boundary splits; prefer balanced lines and punctuation
    # boundaries, while forbidding single-word orphans for phrases of 4+ words.
    candidates = []
    min_words = 2 if len(words) >= 4 else 1
    for split_at in range(min_words, len(words) - min_words + 1):
        left = " ".join(words[:split_at])
        right = " ".join(words[split_at:])
        over = max(0, len(left) - max_line_chars) + max(0, len(right) - max_line_chars)
        boundary_bonus = -5 if re.search(r'[,;:]$', left) else 0
        score = (
            abs(len(left) - len(right)) + over * 3 + boundary_bonus
        )
        candidates.append((score, left, right))

    if candidates:
        _, left, right = min(candidates, key=lambda item: item[0])
        return left + r"\N" + right

    # Keep a long phrase to at most two lines even when one line exceeds target.
    split_at = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
    return " ".join(words[:split_at]) + r"\N" + " ".join(words[split_at:])

def captions(words, max_words, max_chars, max_gap, max_line_chars=42):
    result = []
    for group in group_words(words, max_words, max_chars, max_gap):
        text = " ".join(word_text(w) for w in group).strip()
        if not text:
            continue
        start = float(group[0]["start"])
        end = float(group[-1]["end"])
        # Avoid flash-like captions caused by very short alignment durations.
        if end - start < 0.45:
            end = start + 0.45
        result.append((start, end, wrap_caption(text, max_line_chars)))
    return result



def wav_duration(path):
    """Return exact duration of the extracted mono PCM WAV in seconds."""
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / float(audio.getframerate())

def main():
    p = argparse.ArgumentParser(description="WhisperX subtitle burner for Shorts/Reels")
    p.add_argument("video")
    p.add_argument("--lang", choices=["en", "es"], required=True)
    p.add_argument("--font", default="Arial")
    p.add_argument("--font-size", type=int, default=50)
    p.add_argument("--center-y", type=float, default=71.0)
    p.add_argument("--max-words", type=int, default=8)
    p.add_argument("--max-chars", type=int, default=62, help="Retained for compatibility; phrase grouping uses timing and punctuation")
    p.add_argument("--max-line-chars", type=int, default=42)
    p.add_argument("--max-gap", type=float, default=0.82)
    p.add_argument("--crf", type=int, default=19)
    p.add_argument("--preset", default="medium")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--compute-type", choices=["int8", "float32", "float16"], default="int8")
    p.add_argument("--keep-temp", action="store_true")
    a = p.parse_args()

    video = Path(a.video).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if not shutil.which("ffmpeg"):
        raise FileNotFoundError("FFmpeg not found on PATH.")

    exe, model = get_paths(a.lang)
    work = video.parent / (video.stem + "_subtitle_work")
    work.mkdir(exist_ok=True)
    wav = work / "audio_16k_mono.wav"
    jout = work / "whisperx"
    jout.mkdir(exist_ok=True)
    output = video.with_name(video.stem + "_subtitled_v4_2_1.mp4")

    run([
        "ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1",
        "-ar", "16000", "-c:a", "pcm_s16le", str(wav)
    ])
    run([
        str(exe), str(wav), "--model", str(model), "--language", a.lang,
        "--device", a.device, "--compute_type", a.compute_type,
        "--output_dir", str(jout), "--output_format", "json"
    ])

    js = list(jout.glob("*.json"))
    if not js:
        raise FileNotFoundError("WhisperX JSON output missing.")
    data = json.loads(js[0].read_text(encoding="utf-8-sig"))
    words = data.get("word_segments") or [
        w for s in data.get("segments", []) for w in s.get("words", [])
    ]
    if not words:
        raise RuntimeError("No word-level alignment found in JSON.")

    caps = captions(words, a.max_words, a.max_chars, a.max_gap, a.max_line_chars)
    # Keep the final caption visible through the end of the source audio.
    # WhisperX's final word timestamp can end before the TTS audio actually ends.
    audio_end = wav_duration(wav)
    if caps:
        last_start, last_end, last_text = caps[-1]
        caps[-1] = (last_start, max(last_end, audio_end), last_text)

    ass = work / (video.stem + ".ass")
    width, height = 1080, 1920
    x = width // 2
    y = round(height * a.center_y / 100)

    # ASS alpha: 00 = opaque, FF = transparent. E6 means only about 10% opacity.
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cinematic,{a.font},{a.font_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,4,2,0,5,48,48,18,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with ass.open("w", encoding="utf-8-sig", newline="\n") as f:
        f.write(header)
        for start, end, text in caps:
            text = text.replace("{", r"\{").replace("}", r"\}")
            f.write(
                f"Dialogue: 0,{ts(start)},{ts(max(end, start + 0.45))},"
                    f"Cinematic,,0,0,0,,{{\\an5\\pos({x},{y})\\shad8\\4c&H000000&\\4a&HB3&}}{text}\n"
            )

    sub = str(ass.resolve()).replace("\\", "/").replace(":", r"\:")
    vf = (
        "scale=1080:1920:force_original_aspect_ratio=decrease,"
        "pad=1080:1920:(ow-iw)/2:(oh-ih)/2,"
        f"subtitles='{sub}'"
    )
    run([
        "ffmpeg", "-y", "-i", str(video), "-vf", vf,
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf),
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", str(output)
    ])

    if not a.keep_temp:
        shutil.rmtree(work, ignore_errors=True)
    print(f"\nSUCCESS: {len(caps)} captions")
    print(f"Output: {output}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        print(f"Command failed: {e}", file=sys.stderr)
        sys.exit(e.returncode or 1)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
