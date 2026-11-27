"""Format raw diarization turns for the original Konieshadow file contract."""
import math
from decimal import Decimal, ROUND_HALF_UP


def _milliseconds(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Invalid speaker timestamp')
    return int((Decimal(str(seconds)) * 1000).quantize(Decimal('1'), rounding=ROUND_HALF_UP))


def _timestamp(ms):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}:{minutes:02d}:{seconds:02d}.{fraction:03d}'


class DiarizationPostProcessor:
    def empty_result(self):
        return {'segments': [], 'speakers': {'count': 0, 'labels': [], 'embeddings': {}}}

    def process(self, annotation):
        turns = []
        for segment, _, speaker in annotation.itertracks(yield_label=True):
            if segment.end <= segment.start:
                raise ValueError('Invalid speaker interval')
            start, end = _milliseconds(segment.start), _milliseconds(segment.end)
            # Core API uses integer milliseconds. Preserve even sub-ms turns
            # without emitting zero-duration intervals rejected by its parser.
            end = max(start + 1, end)
            turns.append((start, end, str(speaker)))
        turns.sort(key=lambda turn: (turn[0], turn[2], turn[1]))
        mapping = {}
        segments = []
        for start, end, speaker in turns:
            if speaker not in mapping:
                mapping[speaker] = f'SPEAKER_{len(mapping):02d}'
            segments.append({'speaker': mapping[speaker], 'start': _timestamp(start), 'stop': _timestamp(end)})
        if len(segments) > 100_000 or len(mapping) > 1000:
            raise ValueError('Diarization output exceeds supported contract limits')
        return {'segments': segments, 'speakers': {'count': len(mapping), 'labels': list(mapping.values()), 'embeddings': {}}}

    def process_v3(self, annotation):
        """Retain the old helper entry point for local callers."""
        return self.process(annotation)
