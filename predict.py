"""Replicate file-in/file-out speaker diarization (Community-1)."""
import json
import tempfile
from typing import Optional

from cog import BasePredictor, Input, Path as CogPath
from lib.speaker_diarization_core import SpeakerDiarizationCore


class Predictor(BasePredictor):
    def setup(self):
        self.core = SpeakerDiarizationCore()
        self.core.setup()

    def predict(
        self,
        audio: CogPath = Input(description='Audio file'),
        num_speakers: Optional[int] = Input(description='Exact speaker count, if known', default=None),
        min_speakers: Optional[int] = Input(description='Minimum speaker count', default=None),
        max_speakers: Optional[int] = Input(description='Maximum speaker count', default=None),
    ) -> CogPath:
        result = self.core.process_audio_file(str(audio), num_speakers, min_speakers, max_speakers)
        data = json.dumps(result, ensure_ascii=True, allow_nan=False).encode('utf-8')
        if len(data) > 8 * 1024 * 1024:
            raise ValueError('Diarization output exceeds supported size')
        output = CogPath(tempfile.mkdtemp(prefix='diarization-output-')) / 'output.json'
        output.write_bytes(data)
        return output
