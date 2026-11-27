"""Community-1 inference using bundled weights; no ASR or runtime HF token."""
import os
import wave
from pathlib import Path
from threading import Lock

# Disable optional upstream telemetry before importing pyannote.
os.environ.setdefault('PYANNOTE_METRICS_ENABLED', '0')
from .audio import AudioPreProcessor
from .diarization import DiarizationPostProcessor


def speaker_hints(num_speakers=None, min_speakers=None, max_speakers=None):
    hints = {'num_speakers': num_speakers, 'min_speakers': min_speakers, 'max_speakers': max_speakers}
    if any(v is not None and (type(v) is not int or not 1 <= v <= 1000) for v in hints.values()):
        raise ValueError('Speaker counts must be integers between 1 and 1000')
    if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
        raise ValueError('min_speakers exceeds max_speakers')
    if num_speakers is not None:
        if (min_speakers is not None and num_speakers < min_speakers) or (max_speakers is not None and num_speakers > max_speakers):
            raise ValueError('num_speakers is outside the supplied bounds')
        return {'num_speakers': num_speakers}
    return {k: v for k, v in hints.items() if v is not None}


class SpeakerDiarizationCore:
    def __init__(self, model_name='/models/community-1', use_gpu=True, enable_compile=False):
        # Keep the legacy constructor argument for existing local callers;
        # no torch.compile in this baseline.
        self.model_name = model_name
        self.use_gpu = use_gpu
        self.diarization = None
        self.diarization_post = DiarizationPostProcessor()
        self._lock = Lock()
        self.device = None

    def setup(self):
        import torch
        from pyannote.audio import Pipeline
        model_path = Path(self.model_name)
        if not model_path.is_dir():
            raise RuntimeError('Bundled Community-1 model directory not found')
        if self.use_gpu and not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for the GPU deployment')
        self.device = torch.device('cuda' if self.use_gpu else 'cpu')
        self.diarization = Pipeline.from_pretrained(str(model_path))
        if self.diarization is None:
            raise RuntimeError('Community-1 initialization failed')
        self.diarization.to(self.device)
        revision = model_path / 'UPSTREAM_REVISION'
        if revision.exists():
            print('Community-1 revision:', revision.read_text().strip())

    def process_audio_file(self, audio_path, num_speakers=None, min_speakers=None, max_speakers=None):
        import torch
        if self.diarization is None:
            raise RuntimeError('Call setup() before inference')
        kwargs = speaker_hints(num_speakers, min_speakers, max_speakers)
        audio = AudioPreProcessor()
        try:
            path = audio.process(audio_path)
            # Use in-memory waveform to avoid TorchCodec decoding differences.
            with wave.open(path, 'rb') as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
                    raise RuntimeError('Invalid normalized audio format')
                if wav.getnframes() == 0:
                    raise ValueError('Audio has no samples')
                pcm = bytearray(wav.readframes(wav.getnframes()))
            waveform = torch.frombuffer(pcm, dtype=torch.int16).to(torch.float32).div_(32768).unsqueeze(0)
            with self._lock, torch.inference_mode():
                result = self.diarization({'waveform': waveform, 'sample_rate': 16000}, **kwargs)
                return self.diarization_post.process(result.speaker_diarization)
        finally:
            audio.cleanup()

    def get_device_info(self):
        import torch
        return {'device': str(self.device), 'cuda_available': torch.cuda.is_available(), 'cuda_device_count': torch.cuda.device_count(), 'model_name': self.model_name}
