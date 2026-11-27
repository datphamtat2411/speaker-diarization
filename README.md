# Speaker diarization — Community-1 upgrade

Adapted from [konieshadow/speaker-diarization](https://github.com/konieshadow/speaker-diarization) at `cf44e9b54db11956009cb98f47eab8fcf84af3bc`. The wrapper retains the upstream MIT license and attribution. The pretrained [pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) weights are separately licensed CC BY 4.0; comply with Hugging Face access terms and retain attribution when distributing. No model weights or credentials are included in this source bundle.

## Apply to fork

Fork the upstream repository, clone your fork, create a branch, then extract this ZIP into its root (overwrite the listed files). This is a source overlay, not a Git repository. The legacy `environment.yaml` is not used by Cog; use `requirements.txt` as the dependency baseline. Review the diff before committing. `buid.txt` is superseded by these instructions.

## Build and deploy

1. Accept the model access conditions at the model card and create a read token. Save it outside the repo, e.g. `~/.hf_token`, with permission 600. Never commit it or paste it into a chat. If you have previously distributed images using the original wrapper's copied token, rotate that token.
2. Install Docker and Cog and ensure `docker info` succeeds. Create your Replicate model at https://replicate.com/create (e.g. `datphamtat2411/speaker-diarization`). Decide visibility and review GPU billing.
3. Run:

```sh
python -m unittest discover -s tests -v
cog login
cog push --secret id=HF_TOKEN,src="$HOME/.hf_token" r8.im/datphamtat2411/speaker-diarization
```

Optional local build: `cog build --secret id=HF_TOKEN,src="$HOME/.hf_token"`. Local GPU inference requires a compatible GPU/runtime. The build uses a secret mount, downloads weights using the resolved Hugging Face commit SHA and saves that SHA in `/models/community-1/UPSTREAM_REVISION`. Record the SHA and immutable Replicate version hash after build; future rebuilds should explicitly use the recorded revision in the `snapshot_download` call instead of resolving main again. A new build can pick up newer weights; a deployed version is immutable. Transitive dependencies are not fully locked. No Whisper or runtime HF token is needed.

## Interface

Input: `audio` (required file), optional `num_speakers`, `min_speakers`, `max_speakers`. Bounds are validated. Output: a single JSON file with `segments` (speaker/start/stop), and `speakers` (count/labels/empty embeddings). Raw regular diarization retains overlap and short turns. Labels are meeting-local, not identities. FFmpeg failures fail the prediction. No speech removal or gap merging is applied. The original demo audio default was removed; send the audio explicitly.

## SME Meeting Assistant integration

In `services/ai/src/sme_meeting_ai/core/config.py` on `pre-integration-develop`, extend the existing allowlist regex, keeping the old default until evaluation succeeds:

```python
pattern=r"^(?:konieshadow|datphamtat2411)/speaker-diarization:[a-f0-9]{64}$",
```

Set `AI_DIARIZATION_MODEL=datphamtat2411/speaker-diarization:<64-character Replicate version hash>` after deployment. Change the model name in the pattern if you choose a different Replicate owner/name. Update model registry, provider approval documentation and configuration tests. The existing Replicate adapter sends `audio` and speaker hints to `/v1/predictions` and downloads the JSON file from replicate.delivery. Its parser expects hour:minute:second timestamps, valid labels, and matching counts. No ASR changes are needed for this candidate.

## Verification status

The included tests use synthetic annotations and mock FFmpeg failure. They verify format, hints, short/rare speakers, overlap, and explicit errors without model weights. They do not establish actual diarization quality, Cog image build success, CUDA compatibility or Replicate file delivery. Before promotion: run a GPU prediction, validate the returned JSON through the project's actual parser and run the existing evaluation smoke plus Vietnamese DER/JER benchmarks. Confirm latency/timeout, memory limits and provider security/data handling. Keep old model pinned as rollback until the new version is approved.
