"""Local inference example when dependencies and weights are installed."""
import argparse
import json
from lib.speaker_diarization_core import SpeakerDiarizationCore

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--weights', default='/models/community-1')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--num-speakers', type=int)
    args = parser.parse_args()
    core = SpeakerDiarizationCore(model_name=args.weights, use_gpu=not args.cpu)
    core.setup()
    print(json.dumps(core.process_audio_file(args.audio, num_speakers=args.num_speakers), indent=2))
