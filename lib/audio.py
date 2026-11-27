"""Decode audio with system FFmpeg; preserve the full source timeline."""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


class AudioPreProcessor:
    def __init__(self):
        self._temp = None
        self.output_path = None
        self.error = None

    def process(self, audio_file):
        self.cleanup()
        self.error = None
        self._temp = TemporaryDirectory(prefix='diarization-')
        self.output_path = str(Path(self._temp.name) / 'audio.wav')
        try:
            subprocess.run([
                'ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(audio_file),
                '-map', '0:a:0', '-vn', '-ac', '1', '-ar', '16000',
                '-c:a', 'pcm_s16le', '-f', 'wav', self.output_path,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        except (OSError, subprocess.SubprocessError):
            self.error = 'Audio decoding failed'
            self.cleanup()
            raise RuntimeError(self.error) from None
        return self.output_path

    def cleanup(self):
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None
        self.output_path = None
