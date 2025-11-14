import os
import argparse
import soundfile as sf
import json
import tempfile

from speaker_separation import separate_target_speaker
from diarization_module import diarize_audio
from asr_module import transcribe_audio

def main(mixture_path, target_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    # Load audio files
    print("[INFO] Loading audio files...")
    mixture, sr_mix = sf.read(mixture_path)
    target_sample, sr_target = sf.read(target_path)

    if sr_mix != sr_target:
        raise ValueError("Sampling rates of mixture and target sample must match")

    # 1️⃣ Target speaker separation
    print("[INFO] Separating target speaker...")
    target_audio = separate_target_speaker(mixture, target_sample, sr_mix)

    target_audio_path = os.path.join(output_dir, "target_speaker.wav")
    sf.write(target_audio_path, target_audio, sr_mix)
    print(f"[INFO] Saved separated audio: {target_audio_path}")

    # 2️⃣ Speaker diarization
    print("[INFO] Performing diarization...")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_mix:
        sf.write(tmp_mix.name, mixture, sr_mix)
        diarization_results = diarize_audio(tmp_mix.name)

    # 3️⃣ ASR transcription
    print("[INFO] Transcribing audio per speaker segment...")
    for idx, segment in enumerate(diarization_results):
        start = int(segment["start"] * sr_mix)
        end = int(segment["end"] * sr_mix)
        audio_segment = mixture[start:end]
        text, confidence = transcribe_audio(audio_segment, sr_mix)
        segment["text"] = text
        segment["confidence"] = confidence
        print(f"[INFO] Segment {idx+1}: {text} (conf: {confidence:.2f})")

    # Save results
    diarization_path = os.path.join(output_dir, "diarization.json")
    with open(diarization_path, "w") as f:
        json.dump(diarization_results, f, indent=4)
    print(f"[INFO] Saved diarization + ASR: {diarization_path}")

    print("[INFO] Processing complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixture", required=True, help="Path to mixture audio")
    parser.add_argument("--target", required=True, help="Path to target speaker sample")
    parser.add_argument("--output_dir", default="./output", help="Directory to save outputs")
    args = parser.parse_args()
    main(args.mixture, args.target, args.output_dir)
