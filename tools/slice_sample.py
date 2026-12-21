#!/usr/bin/env python3
"""Slice the 60s LCARS reference WAV into labeled Piper training clips + a cloning prompt."""

import argparse
import pathlib
import subprocess
import sys

SEGMENTS = [
    ("orig_01", 0.00, 0.70, "Working."),
    ("orig_02", 1.40, 7.80, "Long range sensors detect a class two nebula, approximately four light years from our present position."),
    ("orig_03", 8.35, 14.50, "The nebula contains high concentrations of ionized hydrogen and trace amounts of omicron particles."),
    ("orig_04", 14.75, 22.85, "Shield efficiency within the cloud will be reduced by thirty seven percent. Recommend reducing speed to one quarter impulse before entering."),
    ("orig_05", 23.45, 27.25, "Navigational deflector is operating within normal parameters."),
    ("orig_06", 27.65, 30.55, "The ship's chronometer reads fourteen hundred hours, twenty two minutes."),
    ("orig_07", 30.65, 33.25, "Unable to comply."),
    ("orig_08", 33.65, 37.70, "Access to that information is restricted to command level personnel."),
    ("orig_09", 38.15, 40.25, "Please state your authorization code."),
    ("orig_10", 40.35, 41.95, "Authorization accepted."),
    ("orig_11", 42.05, 44.95, "There are four hundred and twelve crew members aboard."),
    ("orig_12", 45.40, 48.80, "Three are currently located in the arboretum on deck eleven."),
    ("orig_13", 49.00, 53.20, "The temperature in the observation lounge has been adjusted to twenty one degrees."),
    ("orig_14", 53.50, 57.30, "Warning. Coolant pressure in the secondary system is falling."),
    ("orig_15", 57.65, 59.55, "Engineering has been notified."),
]

# Clean 13-second prompt clip (segments 2 + 3) ideal for zero-shot TTS cloning.
PROMPT_CLIP = (1.40, 14.50, (
    "Long range sensors detect a class two nebula, approximately four light years "
    "from our present position. The nebula contains high concentrations of ionized "
    "hydrogen and trace amounts of omicron particles."
))


def main() -> int:
    ap = argparse.ArgumentParser(description="Slice LCARS reference WAV into training clips.")
    ap.add_argument("--input", type=pathlib.Path, required=True, help="Input 60s LCARS WAV")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory")
    ap.add_argument("--sample-rate", type=int, default=22050, help="Target Piper sample rate")
    args = ap.parse_args()

    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    meta_lines = []
    for utt_id, start, end, text in SEGMENTS:
        out_wav = wav_dir / f"{utt_id}.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(args.input),
                "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
                "-ar", str(args.sample_rate), "-ac", "1", "-c:a", "pcm_s16le",
                str(out_wav),
            ],
            check=True,
        )
        meta_lines.append(f"{utt_id}.wav|{text}")

    (args.out_dir / "metadata_orig.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    p_start, p_end, p_text = PROMPT_CLIP
    prompt_wav = args.out_dir / "ref_prompt.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(args.input),
            "-ss", f"{p_start:.3f}", "-to", f"{p_end:.3f}",
            "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
            str(prompt_wav),
        ],
        check=True,
    )
    (args.out_dir / "ref_prompt.txt").write_text(p_text + "\n", encoding="utf-8")
    print(f"Wrote {len(SEGMENTS)} training clips + ref_prompt.wav to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
