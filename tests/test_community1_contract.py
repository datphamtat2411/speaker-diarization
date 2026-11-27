import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from lib.diarization import DiarizationPostProcessor
from lib.speaker_diarization_core import speaker_hints
from lib.audio import AudioPreProcessor


class Annotation:
    def __init__(self, rows):
        self.rows = rows

    def itertracks(self, yield_label=False):
        assert yield_label
        for a, b, speaker in self.rows:
            yield SimpleNamespace(start=a, end=b), None, speaker


class ContractTests(unittest.TestCase):
    def format(self, *rows):
        return DiarizationPostProcessor().process(Annotation(rows))

    def test_short_and_rare_speaker_preserved(self):
        result = self.format((0, 100, 'A'), (100, 100.2, 'B'))
        self.assertEqual(result['speakers']['count'], 2)
        self.assertEqual(result['segments'][1]['stop'], '0:01:40.200')

    def test_overlapping_and_unmerged(self):
        result = self.format((0, 1, 'A'), (0.5, 1.5, 'B'), (1.8, 2, 'A'))
        self.assertEqual(len(result['segments']), 3)
        self.assertEqual(result['segments'][0]['stop'], '0:00:01.000')
        self.assertEqual(result['segments'][0]['speaker'], result['segments'][2]['speaker'])

    def test_empty(self):
        self.assertEqual(self.format(), {'segments': [], 'speakers': {'count': 0, 'labels': [], 'embeddings': {}}})

    def test_hour_and_sub_millisecond(self):
        result = self.format((3600.0001, 3600.0002, 'A'))
        self.assertEqual(result['segments'][0]['start'], '1:00:00.000')
        self.assertEqual(result['segments'][0]['stop'], '1:00:00.001')

    def test_invalid_intervals(self):
        for start, stop in [(1, 1), (-1, 2), (0, float('inf'))]:
            with self.subTest(start=start, stop=stop), self.assertRaises(ValueError):
                self.format((start, stop, 'A'))

    def test_stable_order_and_json(self):
        result = self.format((2, 3, 'A'), (0, 1, 'B'))
        self.assertEqual(result['segments'][0]['speaker'], 'SPEAKER_00')
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_hints(self):
        self.assertEqual(speaker_hints(), {})
        self.assertEqual(speaker_hints(3, 2, 4), {'num_speakers': 3})
        self.assertEqual(speaker_hints(None, 2, 4), {'min_speakers': 2, 'max_speakers': 4})
        for hints in [(0,None,None), (5,2,4), (None,5,4), (True,None,None)]:
            with self.subTest(hints=hints), self.assertRaises(ValueError):
                speaker_hints(*hints)

    def test_decode_failure_explicit(self):
        audio = AudioPreProcessor()
        with patch('lib.audio.subprocess.run', side_effect=OSError), self.assertRaises(RuntimeError):
            audio.process('bad.wav')
        self.assertIsNone(audio.output_path)
        self.assertIsNone(audio._temp)


if __name__ == '__main__':
    unittest.main()
