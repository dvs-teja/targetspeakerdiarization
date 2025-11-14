from pydub import AudioSegment

# Paths to your files
speaker1_path = "data/speaker1.flac"   # target speaker
speaker2_path = "data/speaker2.flac"   # other speaker

# Load FLAC files
speaker1 = AudioSegment.from_file(speaker1_path, format="flac")
speaker2 = AudioSegment.from_file(speaker2_path, format="flac")

# Step 1: Export target sample (first 5 seconds of speaker 1)
target_sample = speaker1[:5000]  # 5000 ms = 5 seconds
target_sample.export("data/target_sample.wav", format="wav")
print("✅ target_sample.wav created successfully!")

# Step 2: Mix both speakers to simulate multi-speaker audio
# Make both same length for mixing
min_len = min(len(speaker1), len(speaker2))
mix = speaker1[:min_len].overlay(speaker2[:min_len])

mix.export("data/mixture_audio.wav", format="wav")
print("✅ mixture_audio.wav created successfully!")
