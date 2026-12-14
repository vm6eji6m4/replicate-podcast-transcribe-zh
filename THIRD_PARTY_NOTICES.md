# Third-party notices（licence facts checked 2026-12-14; not legal advice）

This project's own code is MIT. It builds on the following third-party work; each keeps its own license.

## Software (installed at build time via cog.yaml; not copied into this repo)
| Component | Role | License |
|---|---|---|
| faster-whisper (SYSTRAN) 1.1.1 | speech recognition | MIT |
| CTranslate2 (OpenNMT) | inference backend of faster-whisper | MIT |
| pyannote.audio 3.3.0 | speaker diarization | MIT |
| PyTorch / torchaudio 2.3.1 | tensor runtime | BSD-3-Clause |
| NumPy 1.26.4, huggingface-hub 0.23.5, python-dotenv 1.0.1 | utilities | BSD / Apache-2.0 / BSD（各上游 LICENSE 為準，未逐一重核）|
| Cog (Replicate) | packaging | Apache-2.0（未重核）|

## Models (downloaded at run time, not redistributed here)
| Model | License tag | Condition |
|---|---|---|
| Whisper weights via faster-whisper (SYSTRAN/faster-whisper-*) | MIT（模型卡） | — |
| pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0 | MIT（模型卡） | **Gated**: the user must accept the access conditions on Hugging Face and supply their own token; those conditions are shown only after login and were not read. Nothing from these models is bundled here. |
| The pyannote model cards list training data (AISHELL, AMI, DIHARD, VoxConverse, Ego4D…) that carry their own terms; not checked. | | |

## Word lists (only if the `vocab/` commits are published — currently local only)
- **Ministry of Education Dictionary** (重編國語辭典修訂本; 臺灣閩南語常用詞辭典; 臺灣客家語常用詞辭典), via g0v/moedict-data*: text © Ministry of Education, R.O.C., licensed **CC BY-ND 3.0 Taiwan** (姓名標示—禁止改作). MOE's page allows reproduction and distribution including commercial use, but not modification. The g0v README states MOE's interpretation that the ND limit covers the text itself and not format conversion or later use; the converted/arranged form is released CC0 by the g0v contributors. The Mandarin-comparison tables in the 台語／客語 repos are explicitly *outside* the MOE license. Required: credit "教育部" and the dictionary name, link the license, and do not alter the entry text.
- **FrequencyWords** (hermitdave; built from OpenSubtitles): **code MIT, content CC-BY-SA-4.0**. Any word list derived from it must carry attribution and be shared under CC-BY-SA-4.0 (or compatible).

