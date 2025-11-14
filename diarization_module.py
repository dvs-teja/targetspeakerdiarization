from pyAudioAnalysis import audioSegmentation as aS

def diarize_audio(waveform_path, n_speakers=2):
    """
    Returns list of segments with speaker IDs and start/end times
    [{"speaker": "SPEAKER_0", "start": t0, "end": t1}, ...]
    """
    flags, classes, centers = aS.speakerDiarization(waveform_path, n_speakers=n_speakers)
    segments = []
    frame_duration = 0.025  # pyAudioAnalysis frame step
    current_speaker = flags[0]
    start_time = 0.0

    for i, speaker in enumerate(flags):
        if speaker != current_speaker or i == len(flags)-1:
            end_time = i * frame_duration
            segments.append({
                "speaker": f"SPEAKER_{current_speaker}",
                "start": start_time,
                "end": end_time
            })
            start_time = end_time
            current_speaker = speaker
    return segments
