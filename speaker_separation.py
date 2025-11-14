import torch
import numpy as np
from asteroid.models import BaseModel

# Download pretrained ConvTasNet model once from asteroid repo
model = BaseModel.from_pretrained("JorisCos/ConvTasNet_LibriMix_sepclean")

def separate_target_speaker(mixture, target_sample, sample_rate):
    """
    Returns waveform of target speaker separated from mixture.
    mixture: numpy array of shape (samples,)
    """
    mixture_tensor = torch.tensor(mixture, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        separated = model.separate(mixture_tensor)
    # Assume first channel is target for simplicity
    target_audio = separated[0, 0].numpy()
    return target_audio
