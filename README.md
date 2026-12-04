# Bengali ASR benchmark

A controlled comparison of fifteen Bengali speech-to-text models on eleven evaluation sets. Six models are
public checkpoints; nine are the author's Bengali fine-tunes, marked ‡ (private, except Rumble-2-Flash bn, public but gated;
Rumble-2-Flash bn-BD is retired). Three of them have two rows: Whistle bn-BD, a 55M-parameter on-device model measured on an A100
and on CPU, Rumble-2-Flash bn-BD, scored under plain greedy decoding and under its model card's recommended
decoding, and Rumble-2-Flash bn, scored under the same two decodings. The sets are:

- the FLEURS Bengali test split;
- 1,000-utterance samples of six Indian sets: Vaani, SPRING-INX R1 and R2, Kathbath (known- and
  unknown-speaker) and IndicVoices conversational;
- 1,000-utterance samples of four sets added on 14 Oct 2026: SUBAK.KO and BanSpeech (Bangladeshi standard
  Bangla), Common Voice 17 (crowd-sourced) and Ben-10 (Bangladeshi regional dialects).

**Every score in this README is on the cleaned subsets of these sets**: a clip is scored only if it is at
least 0.5 s long and its reference contains no digit, which keeps 10,291 of the 10,920 test clips. The rule,
the reason for it and the exact clip lists are under [Cleaned subsets](#cleaned-subsets).

Every decode ran on one Colab A100-SXM4-40GB, one model at a time, greedy at batch 1, through the same
audio path and the same scorer, so accuracy and speed are comparable across the tables. The exceptions are
Whistle bn-BD, run later on an A100-SXM4-80GB in JAX (greedy, batch 1) and on CPU in its own engine (see
[On-device model: Whistle bn-BD](#on-device-model-whistle-bn-bd)), Granite Speech 5.0 2B bn-BD, added
on 23 Oct 2026 and decoded with the same harness on another A100-SXM4-40GB, Rumble-2-Flash bn-BD, added
on 21 Nov 2026 with the same harness on an A100-SXM4-80GB (the same chip with more memory; its timing on an
A100-SXM4-40GB, comparable with the other rows, is being measured; see
[Rumble-2-Flash bn-BD: plain and recommended decoding](#rumble-2-flash-bn-bd-plain-and-recommended-decoding)),
and Rumble-2-Flash bn, added on 27 Nov 2026 with the same harness backend and audio path on a B200 under
vLLM 0.34 (accuracy; its timing was measured in a separate run of the same harness on an A100-SXM4-80GB; see
[Rumble-2-Flash bn: plain and recommended decoding](#rumble-2-flash-bn-plain-and-recommended-decoding)),
and Indic-Transcribe-core and Hima-ASR, added on 27 Nov 2026 with the same audio path and scorer on an RTX A6000 under
their documented Hugging Face transformers runtime (see
[Indic-Transcribe-core and Hima-ASR](#indic-transcribe-core-and-hima-asr)).
Every other autoregressive decoder (Voxtral Mini, Whisper Medium, Whisper turbo, Qwen3-ASR, Granite Speech,
Rumble-2-Flash) ran through vLLM, except Hima-ASR and Indic-Transcribe-core (transformers); the CTC and RNN-T models, Canary and Wav2Vec2 through NeMo or PyTorch. Voxtral
Mini and Qwen3-ASR were also decoded together on one A100 and on one B200 (see
[Two-model comparison on one GPU](#two-model-comparison-on-one-gpu)).

The ‡ models are private or gated, so not every reader can run them; they are here to place the author's
own fine-tunes in the public field.

Report: [`asr_benchmark.pdf`](asr_benchmark.pdf), a short summary centred on Voxtral Mini bn-BD on the full
sets (Rumble-2-Flash included, Granite Speech not), plus one page for the two-model comparison, rendered
by `make_report.py` from the committed summaries. Its first three pages predate the cleaned subsets. This
README has the current tables and intervals.

## Cleaned subsets

**Rule.** A clip is removed if it is shorter than 0.5 s (the manifest's duration) or if any character of
its reference is a digit (Python `str.isdigit()`: ASCII 0–9 and Bengali ০–৯). Nothing else changes: the
references that stay, every model's hypotheses and the scorer are those of the full sets.

**Why.**

- A clip under half a second holds a word or two, so it says little about recognition and a single error
  swings its score. All 82 such clips are IndicVoices conversational replies.
- A reference that writes a number in digits cannot be matched by a model that writes numbers as Bengali
  words, which is what most of these models do, so those clips measured number formatting rather than
  recognition: 187 FLEURS test, 288 SUBAK.KO and 72 BanSpeech references.

**Same clips for every model.** The rule reads only the manifests (duration and reference), never a model's
output.

| Set | Full | Removed (< 0.5 s) | Removed (digits) | Scored |
|---|---:|---:|---:|---:|
| FLEURS test | 920 | 0 | 187 | 733 |
| Vaani test | 1,000 | 0 | 0 | 1,000 |
| SPRING-INX R1 eval | 1,000 | 0 | 0 | 1,000 |
| SPRING-INX R2 eval | 1,000 | 0 | 0 | 1,000 |
| Kathbath (known spk) | 1,000 | 0 | 0 | 1,000 |
| Kathbath (unknown spk) | 1,000 | 0 | 0 | 1,000 |
| IndicVoices conversational | 1,000 | 82 | 0 | 918 |
| SUBAK.KO test | 1,000 | 0 | 288 | 712 |
| BanSpeech | 1,000 | 0 | 72 | 928 |
| Common Voice 17 test | 1,000 | 0 | 0 | 1,000 |
| Ben-10 validation (dialects) | 1,000 | 0 | 0 | 1,000 |
| All | 10,920 | 82 | 547 | 10,291 |

- **Clip lists:** [`clean_subsets/`](clean_subsets/)`<set>.json` lists the kept clips and the removed ones
  under each reason, by `utt_id` (FLEURS: by file name). `score_clean.py` rebuilds the lists from the
  manifests, stops if a committed list disagrees, and re-scores every model's committed predictions on the
  kept clips with `bench_score.norm` and jiwer, with 95 % bootstraps over distinct references, into
  [`outputs_clean/summary_clean.json`](outputs_clean/summary_clean.json).
- **Effect:** cleaning lowers each model's average WER over the eleven sets by 0.4–1.0 points and leaves
  the order nearly unchanged.
- **Full sets:** their scores stay in `outputs_fleurs/summary.json`, `outputs_fleurs/clean_test_table.json`
  and `outputs_multiset/summary_multiset.json`.

## Which one to use

Public models:

- **`bodhan-ai/indic-transcribe-core`** (gated): the lowest average WER of all rows (21.8 %), third by average rank,
  and the lowest WER of all models on FLEURS (10.81 %), both SPRING sets, IndicVoices and BanSpeech. Its card does
  not list its training data, and Kathbath, SPRING-INX and IndicVoices may be in-domain for it (see
  [Indic-Transcribe-core and Hima-ASR](#indic-transcribe-core-and-hima-asr)).
- **`Prahaladha/hima-asr`**: ninth by average rank (23.3 % average WER) and the best public model on Vaani (19.7 %),
  at 459.6M parameters; its training data is not listed either.
- **`ehzawad/stt_bn_fastconformer_ctc`**: the best of the four earlier public models on Vaani and both SPRING sets,
  with 14.6 % WER on FLEURS at 88 ms per clip.
- **`hishab/titu_stt_bn_conformer_large`**: the lowest WER of all models on both Kathbath sets and Common Voice,
  and 10.83 % on FLEURS (Indic-Transcribe-core 10.81 %), i.e. read speech, at the same latency. Its card lists Kathbath, Common Voice and
  FLEURS as training data, and it is **last on Vaani** (33.1 %).
- **Whisper Medium**: second of the four earlier public models on most sets and the best of them on BanSpeech
  (21.9 %), at 304 ms per clip under vLLM.

All models by average rank over the eleven cleaned sets:

| Model | Average rank (1 is best) | Sets with the lowest WER | Average WER | Average CER |
|---|---:|---|---:|---:|
| Whisper turbo bn-BD ‡ | 4.3 | — | 21.9% | 9.9% |
| Qwen3-ASR 1.7B bn-BD ‡ | 4.4 | — | 21.9% | 9.8% |
| Indic-Transcribe-core (Bodhan AI) | 4.7 | FLEURS, SPRING R1, SPRING R2, IndicVoices, BanSpeech | 21.8% | 9.3% |
| Canary 1B v2 bn-BD ‡ | 5.1 | — | 23.1% | 10.4% |
| Voxtral Mini bn-BD ‡ | 5.8 | SUBAK.KO | 22.8% | 10.2% |
| FastConformer hybrid bn-BD ‡ | 6.5 | Ben-10 | 22.4% | 9.8% |
| Conformer Large (hishab) | 7.5 | Kathbath ×2, Common Voice (trained on all three) | 25.5% | 10.7% |
| Rumble-2-Flash bn ‡ (recommended decoding) | 7.5 | Vaani, Ben-10 | 23.0% | 9.6% |
| Hima-ASR (Prahaladha) | 7.6 | — | 23.3% | 10.3% |
| Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn; recommended decoding) | 7.9 | — | 22.8% | 9.7% |
| Rumble-2-Flash bn ‡ (plain greedy) | 7.9 | Vaani | 23.6% | 10.1% |
| Granite Speech 5.0 2B bn-BD ‡ | 8.8 | — | 23.6% | 10.6% |
| Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn; plain greedy) | 8.8 | — | 24.4% | 10.6% |
| Whisper Medium | 9.2 | — | 26.1% | 12.5% |
| ehzawad FastConformer-CTC | 11.3 | — | 25.9% | 11.6% |
| Whistle bn-BD ‡ (55M, CPU engine) | 13.3 | — | 29.2% | 14.2% |
| Whistle bn-BD ‡ (55M, A100, greedy) | 14.2 | — | 35.6% | 20.5% |
| Wav2Vec2 | 14.7 | — | 33.2% | 13.1% |

Ranks and averages weight the eleven sets equally; Ben-10's 60–82 % error rates dominate the average WER
(121 % for greedy Whistle on the A100, see below). The two Whistle rows are one checkpoint under two
runtimes, and the two Rumble-2-Flash bn-BD rows and the two Rumble-2-Flash bn rows are each one checkpoint under two
decodings, so each row is ranked against the fourteen other models, not against its sibling; the other ranks are those
with Whistle's CPU row and the plain-greedy row of each Rumble-2-Flash model.
Several leads are inside their intervals (see [Paired comparisons](#paired-comparisons)).

- **Whisper turbo bn-BD** is the most accurate of the ‡ models on Indian conversational speech, but its multilingual
  tokenizer spends about 13 tokens per Bengali word, so its longest pieces run into the 448-token decoder
  limit (36 of the full 920 FLEURS test clips, 403 of 1,000 Ben-10 clips), and it is among the slowest
  models here (700 ms).
- **Voxtral Mini bn-BD** has the lowest error rate on SUBAK.KO and the lowest of the ‡ models on BanSpeech (Indic-Transcribe-core is
  lower there), though not separably from Canary on SUBAK.KO or Qwen3-ASR on BanSpeech.
- **FastConformer hybrid bn-BD** is best on the Ben-10 dialects and runs in 0.1 s per clip, 2–9× faster
  than the other private models except Whistle bn-BD (139 ms on the A100).
- **Rumble-2-Flash bn-BD**, the newest and at 415.0M parameters the smallest of the models decoded through
  vLLM, leads on no set: the best other model is lower by 1.8 points (SUBAK.KO) to 4.5 points (SPRING R2)
  on ten sets, each outside its interval. Under plain greedy decoding it is tenth by average rank (24.4 %
  average WER), held back by Ben-10, where 22 of its 1,000 recordings run to the 500-token cap repeating a
  phrase (81.9 %). With its model card's recommended decoding it is ninth (22.8 %, the fifth-lowest
  average WER; Ben-10 63.9 %), see
  [Rumble-2-Flash bn-BD: plain and recommended decoding](#rumble-2-flash-bn-bd-plain-and-recommended-decoding).
  Its timing on an A100-SXM4-40GB is being measured.
- **Rumble-2-Flash bn** has the lowest WER of all models on Vaani (18.89 %, 0.78 points below Hima-ASR, inside
  the interval, and 2.5 points below Whisper turbo). Under plain greedy decoding it is ninth by average rank (23.6 % average WER; Ben-10
  67.4 %); with its recommended decoding it is seventh (23.0 %), and its Ben-10 score of 60.7 % is the lowest of all
  rows, inside the interval of the FastConformer hybrid's 60.9 %, see
  [Rumble-2-Flash bn: plain and recommended decoding](#rumble-2-flash-bn-plain-and-recommended-decoding).
  On an A100-SXM4-80GB it takes 66 ms per FLEURS test clip (vLLM 0.31, batch 1).
- **Granite Speech 5.0 2B bn-BD** is tenth by average rank (23.6 % average WER; Rumble-2-Flash bn's plain-greedy row
  ranks just above it). It leads on
  no set: the best other model is lower by 0.8 points on SUBAK.KO (its closest set, 6.2 %) up to 8.5 points on
  Ben-10, each outside its interval, and it is the slowest model here (961 ms per FLEURS clip).

## Bangladeshi and crowd-sourced test sets

| Set | Source | Speech | Sampled |
|---|---|---|---|
| SUBAK.KO test | SUST, [`SUST-CSE-Speech/SUBAK.KO`](https://huggingface.co/datasets/SUST-CSE-Speech/SUBAK.KO), CC-BY-4.0 | Bangladeshi standard Bangla, studio-read and broadcast | 1,000 of 6,533, by corpus folder |
| BanSpeech | SUST, [`SUST-CSE-Speech/banspeech`](https://huggingface.co/datasets/SUST-CSE-Speech/banspeech), CC-BY-NC-4.0 (card text: CC-BY-4.0) | 13 broadcast domains: news, parliament, talk shows, drama, lectures, children's voices and more | 1,000 of 8,085, by domain |
| Common Voice 17 test | Mozilla, via [`fixie-ai/common_voice_17_0`](https://huggingface.co/datasets/fixie-ai/common_voice_17_0), CC0 | crowd-sourced read sentences; speaker region blank for 98.5 % of clips | 1,000 of 9,327, by the gender field |
| Ben-10 validation | Bengali.AI, [`bengaliAI/Ben-10`](https://huggingface.co/datasets/bengaliAI/Ben-10), CC0 | Bangladeshi regional dialects in dialect spelling, 12 districts | 1,000 of 1,666, by district |

`build_multiset_bd.py` builds them from those repositories at pinned commits, converts each clip with
ffmpeg 6.1.1 to 16 kHz PCM16 and writes the manifests under [`multiset/`](multiset/) with per-file SHA-256.
Ben-10's test split is private, so its public validation split stands in.

**WER on the four sets, cleaned subsets** (712, 928, 1,000 and 1,000 clips; best per column in bold; 95 %
intervals in brackets; flags as below):

| Model | SUBAK.KO test | BanSpeech | Common Voice 17 test | Ben-10 validation (dialects) |
|---|---:|---:|---:|---:|
| Whisper turbo bn-BD ‡ | 8.60% [7.0–11.0] | 20.08% [18.6–21.7] | 9.59% [8.8–10.4] | 62.21% [60.8–63.6] |
| Qwen3-ASR 1.7B bn-BD ‡ | 7.16% [5.4–10.2] | 19.37% [18.0–20.8] | 9.88% [8.4–12.0] | 63.39% [61.2–65.7] |
| Indic-Transcribe-core (Bodhan AI) | 13.64% [12.8–14.5] <sub>U</sub> | **16.47%** [15.3–17.7] <sub>U</sub> | 10.84% [10.0–11.6] <sub>U</sub> | 68.58% [66.4–71.0] <sub>U</sub> |
| Canary 1B v2 bn-BD ‡ | 5.57% [4.9–6.3] | 21.19% [19.7–22.8] | 9.51% [8.7–10.3] | 76.42% [71.9–81.3] |
| Voxtral Mini bn-BD ‡ | **5.42%** [4.8–6.1] | 19.24% [18.0–20.5] | 10.32% [9.5–11.2] | 69.97% [65.5–75.1] |
| FastConformer hybrid bn-BD ‡ | 8.35% [7.4–9.4] | 22.03% [20.6–23.6] | 10.51% [9.7–11.4] | **60.91%** [59.7–62.1] |
| Conformer Large (hishab) | 7.85% [6.9–8.8] <sub>S</sub> | 25.44% [23.9–27.1] <sub>N</sub> | **7.35%** [6.7–8.0] <sub>S</sub> | 63.54% [62.3–64.8] <sub>N</sub> |
| Rumble-2-Flash bn ‡ (recommended decoding) | 15.64% [14.8–16.6] | 22.14% [20.5–23.8] | 10.51% [9.7–11.3] | **60.69%** [59.2–62.3] |
| Hima-ASR (Prahaladha) | 10.23% [9.5–11.0] <sub>U</sub> | 20.84% [19.5–22.2] <sub>U</sub> | 11.66% [10.8–12.6] <sub>U</sub> | 74.14% [72.7–75.5] <sub>U</sub> |
| Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn; recommended decoding) | 7.13% [6.4–7.9] | 20.73% [19.3–22.1] | 11.14% [10.2–12.0] | 63.89% [62.4–65.4] |
| Rumble-2-Flash bn ‡ (plain greedy) | 15.64% [14.8–16.6] | 22.09% [20.5–23.8] | 10.51% [9.7–11.3] | 67.37% [62.8–72.8] |
| Granite Speech 5.0 2B bn-BD ‡ | 6.23% [5.3–7.3] | 22.91% [21.4–24.5] | 10.99% [10.1–11.9] | 69.39% [67.5–71.4] |
| Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn; plain greedy) | 7.21% [6.5–8.0] | 20.66% [19.3–22.0] | 11.14% [10.2–12.0] | 81.90% [74.3–90.2] |
| Whisper Medium | 16.48% [15.6–17.4] <sub>U</sub> | 21.93% [20.5–23.4] <sub>U</sub> | 10.12% [9.3–11.0] <sub>U</sub> | 74.79% [73.6–75.9] <sub>U</sub> |
| ehzawad FastConformer-CTC | 13.67% [12.5–14.8] | 26.66% [25.1–28.3] | 12.14% [11.2–13.0] | 76.92% [75.8–78.0] |
| Whistle bn-BD ‡ (55M, CPU engine) | 13.36% [12.3–14.5] | 30.28% [28.4–32.3] | 17.10% [16.0–18.2] | 79.87% [78.3–81.4] |
| Whistle bn-BD ‡ (55M, A100, greedy) | 18.84% [15.1–23.3] | 32.69% [29.1–38.0] | 20.53% [17.9–23.8] | 120.86% [114.9–127.2] |
| Wav2Vec2 | 21.55% [20.6–22.5] <sub>U</sub> | 31.33% [29.6–33.0] <sub>U</sub> | 16.70% [15.7–17.7] <sub>U</sub> | 80.50% [79.5–81.5] <sub>U</sub> |

**What the table says.**

- **Voxtral Mini bn-BD ‡** has the lowest error rate on SUBAK.KO and the lowest of the ‡ models on BanSpeech. Against the best of
  the four earlier public models it is clearly lower on both: −2.43 points [−3.24, −1.66] against Conformer Large on SUBAK.KO and
  −2.69 [−3.67, −1.70] against Whisper Medium on BanSpeech (paired, 95 % reference-clustered bootstrap).
  Against the other private models it is not separable: −0.14 [−0.53, +0.24] against Canary on SUBAK.KO,
  −0.13 [−1.10, +0.83] against Qwen3-ASR on BanSpeech.
- **Indic-Transcribe-core** has the lowest error rate on BanSpeech (16.47 %), 2.77 points [1.79, 3.74] below Voxtral
  Mini; on SUBAK.KO it reads 13.64 % and Hima-ASR 10.23 % (BanSpeech 20.84 %).
- **Granite Speech bn-BD ‡** is third on SUBAK.KO (6.23 %, +0.81 [+0.19, +1.58] behind Voxtral Mini) and
  eighth on BanSpeech (22.91 %).
- **Rumble-2-Flash bn-BD ‡** is fifth on SUBAK.KO (7.21 %, +1.79 [+1.34, +2.28] behind Voxtral Mini) and
  fourth on BanSpeech (20.66 %, +1.42 [+0.47, +2.38] behind Voxtral Mini); its recommended decoding reads 7.13 %
  and 20.73 %.
- **Rumble-2-Flash bn ‡** reads 15.64 % on SUBAK.KO, 22.09 % on BanSpeech and 10.51 % on Common
  Voice; its recommended decoding reads 15.64 %, 22.14 % and 10.51 %.
- **Digits.** The 288 SUBAK.KO and 72 BanSpeech references that write numbers as digits are outside the
  cleaned subsets (see [Cleaned subsets](#cleaned-subsets)); full-set scores are in
  `outputs_multiset/summary_multiset.json`.
- **Common Voice** is not a clean head-to-head for Conformer Large, whose card lists Common Voice.
- **Ben-10** is regional dialect speech written in dialect spelling, and every model misses most words.
  The hybrid FastConformer reads 60.9 %, Whisper turbo 62.2 % (403 of its 1,000 clips hit the 448-token
  limit), Qwen3-ASR 63.4 % and Conformer Large 63.5 %. Voxtral Mini (70.0 %) and Qwen3-ASR each ran to their
  500-token cap on 18 clips, mostly repeating a word; without them Voxtral Mini reads 61.2 %. Granite Speech
  (69.4 %) ran to its length cap on 42 clips; without them it reads 65.9 %. Rumble-2-Flash under plain
  greedy decoding (81.9 %) ran to its 500-token cap on 22 clips, 20 of them repeating a word or phrase;
  without them it reads 64.6 %. These are conditional diagnostics, since those clips stay in the scores.
  Rumble-2-Flash's recommended decoding, which cuts those loops, reads 63.9 % (see
  [Rumble-2-Flash bn-BD: plain and recommended decoding](#rumble-2-flash-bn-bd-plain-and-recommended-decoding)).
  Rumble-2-Flash bn reads 67.4 % under plain greedy decoding (10 clips reach the 500-token cap) and
  60.7 % under its recommended decoding. Indic-Transcribe-core reads 68.6 % and Hima-ASR 74.1 %.
  Canary (76.4 %) produced 37 outputs more than 2.5× the reference's length. Greedy Whistle bn-BD on the
  A100 produced 104 such outputs, repeating a word or phrase up to its length cap, hence its 120.9 % (more
  insertions than reference words); the same checkpoint in its CPU engine produced 5 and reads 79.9 %.
- ehzawad FastConformer-CTC returned 24 empty hypotheses on Ben-10 and the hybrid FastConformer 5 on the
  cleaned SUBAK.KO and 6 on the cleaned BanSpeech; they count as full errors.

## Official test splits beyond FLEURS

Vaani (ARTPARK-IISc, spontaneous image-description speech from Indian districts) and SPRING-INX R1/R2
(IIT Madras, conversational; about half the utterances contain Latin-script words) are not listed as
training data on the cards of the other publishers' models (Hima-ASR and Indic-Transcribe-core list no training data at all). Kathbath (AI4Bharat IndicSUPERB, read speech) and IndicVoices
(AI4Bharat, conversational and extempore speech) complete the six; Conformer Large's card lists Kathbath.
Each set is a seeded, stratified 1,000-utterance sample of the official split (1.3–2.6 h of audio per
set); manifests with per-file SHA-256 are under [`multiset/`](multiset/), predictions under
[`outputs_multiset/`](outputs_multiset/). The cleaning rule removes clips only from IndicVoices
conversational (82 replies under 0.5 s); the other five sets are scored whole.

**WER on the official-split subsets, cleaned** (best per column in bold; 95 % intervals in brackets):

| Model | Vaani test | SPRING-INX R1 eval | SPRING-INX R2 eval | Kathbath (known spk) | Kathbath (unknown spk) | IndicVoices conversational |
|---|---:|---:|---:|---:|---:|---:|
| Whisper turbo bn-BD ‡ | 21.38% [20.3–22.5] | 36.30% [35.1–37.6] | 36.13% [34.8–37.5] | 10.43% [9.7–11.1] | 10.42% [9.7–11.2] | 12.99% [12.0–14.0] |
| Qwen3-ASR 1.7B bn-BD ‡ | 22.68% [20.9–25.2] | 37.62% [36.2–39.2] | 36.89% [35.3–38.8] | 10.26% [9.5–11.0] | 10.37% [9.6–11.1] | 11.91% [11.0–12.8] |
| Indic-Transcribe-core (Bodhan AI) | 19.73% [18.7–20.8] <sub>U</sub> | **33.40%** [32.2–34.6] <sub>U</sub> | **32.87%** [31.7–34.1] <sub>U</sub> | 11.44% [10.6–12.3] <sub>U</sub> | 11.47% [10.7–12.3] <sub>U</sub> | **10.80%** [10.0–11.6] <sub>U</sub> |
| Canary 1B v2 bn-BD ‡ | 21.92% [20.8–23.1] | 36.79% [35.6–38.0] | 36.75% [35.2–38.7] | 10.96% [10.2–11.7] | 11.00% [10.2–11.8] | 12.65% [11.8–13.5] |
| Voxtral Mini bn-BD ‡ | 22.08% [20.9–23.2] | 36.87% [35.7–38.2] | 40.01% [36.6–44.3] | 10.77% [10.0–11.5] | 10.82% [10.1–11.6] | 13.34% [12.5–14.3] |
| FastConformer hybrid bn-BD ‡ | 22.53% [21.4–23.7] | 36.92% [35.7–38.2] | 36.60% [35.4–37.9] | 11.60% [10.8–12.4] | 11.41% [10.6–12.2] | 12.63% [11.8–13.5] |
| Conformer Large (hishab) | 33.10% [31.8–34.5] <sub>N</sub> | 42.46% [41.2–43.8] <sub>N</sub> | 42.25% [40.9–43.6] <sub>N</sub> | **9.33%** [8.6–10.1] <sub>S</sub> | **8.79%** [8.1–9.5] <sub>S</sub> | 29.30% [27.9–30.8] <sub>N</sub> |
| Rumble-2-Flash bn ‡ (recommended decoding) | **18.89%** [17.7–20.1] | 37.75% [36.5–39.0] | 37.21% [35.9–38.5] | 11.97% [11.2–12.8] | 11.36% [10.6–12.2] | 13.94% [13.1–14.9] |
| Hima-ASR (Prahaladha) | 19.67% [18.5–20.8] <sub>U</sub> | 33.74% [32.5–35.0] <sub>U</sub> | 33.03% [31.8–34.4] <sub>U</sub> | 13.29% [12.5–14.1] <sub>U</sub> | 12.50% [11.7–13.3] <sub>U</sub> | 13.16% [12.3–14.1] <sub>U</sub> |
| Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn; recommended decoding) | 22.85% [21.7–24.0] | 37.86% [36.6–39.1] | 37.37% [36.1–38.7] | 11.82% [11.0–12.6] | 11.43% [10.7–12.2] | 13.38% [12.5–14.3] |
| Rumble-2-Flash bn ‡ (plain greedy) | **18.89%** [17.7–20.1] | 37.72% [36.5–39.0] | 37.19% [35.9–38.5] | 11.97% [11.2–12.8] | 11.36% [10.6–12.2] | 13.82% [12.9–14.7] |
| Granite Speech 5.0 2B bn-BD ‡ | 22.52% [21.4–23.7] | 39.15% [37.8–40.5] | 38.08% [36.8–39.5] | 11.72% [10.9–12.5] | 11.46% [10.7–12.3] | 14.04% [13.1–15.0] |
| Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn; plain greedy) | 22.85% [21.7–24.0] | 37.82% [36.6–39.1] | 37.37% [36.1–38.7] | 11.82% [11.0–12.6] | 11.43% [10.7–12.2] | 13.28% [12.4–14.2] |
| Whisper Medium | 26.35% [25.1–27.6] <sub>U</sub> | 40.04% [38.8–41.3] <sub>U</sub> | 39.71% [38.5–40.9] <sub>U</sub> | 9.70% [9.0–10.4] <sub>U</sub> | 9.91% [9.2–10.6] <sub>U</sub> | 24.43% [23.2–25.7] <sub>U</sub> |
| ehzawad FastConformer-CTC | 24.67% [23.5–25.9] | 39.23% [38.0–40.5] | 38.42% [37.2–39.7] | 13.38% [12.6–14.2] | 13.43% [12.6–14.3] | 12.26% [11.4–13.1] |
| Whistle bn-BD ‡ (55M, CPU engine) | 27.43% [26.1–28.7] | 43.38% [42.1–44.8] | 42.19% [40.9–43.5] | 15.61% [14.7–16.5] | 15.82% [14.9–16.8] | 19.32% [18.1–20.5] |
| Whistle bn-BD ‡ (55M, A100, greedy) | 28.74% [27.3–30.3] | 48.08% [45.5–51.1] | 47.51% [44.6–50.7] | 17.57% [16.0–19.5] | 17.36% [15.9–19.3] | 20.95% [19.5–22.5] |
| Wav2Vec2 | 31.28% [29.9–32.7] <sub>U</sub> | 47.28% [46.1–48.6] <sub>U</sub> | 47.31% [46.1–48.5] <sub>U</sub> | 19.07% [18.1–20.0] <sub>U</sub> | 18.80% [17.9–19.7] <sub>U</sub> | 32.72% [31.3–34.2] <sub>U</sub> |

Provenance flags, for the other publishers' models only, from their model cards: **N**, the card does not list this corpus; **S**, the model
trained on another split of this corpus; **U**, the card does not say either way. The author's models (‡ and
ehzawad FastConformer-CTC) carry no flag. None of the three means "verified clean".

**What the table says.**

- The FLEURS ranking does not transfer. Conformer Large, 10.8 % on FLEURS (0.02 points behind Indic-Transcribe-core), is the
  last public model on Vaani (33.1 %) and third of four on both SPRING sets. [Its model card](https://huggingface.co/hishab/titu_stt_bn_conformer_large)
  lists read and broadcast corpora (OpenSLR, Bengali.AI, MadASR, Kathbath, Common Voice, FLEURS,
  SUBAK.KO, Shrutilipi, Vasha-Bichita, IndicTTS) and none of Vaani, SPRING-INX or IndicVoices.
- Among the public models, Hima-ASR leads on Vaani (19.7 %) and Indic-Transcribe-core on both SPRING sets
  (33.4 / 32.9 %), the lowest of all models there. Of the four earlier public models, `ehzawad/stt_bn_fastconformer_ctc` leads on Vaani and both SPRING sets, with
  Whisper Medium second on each.
- The private fine-tunes are lower than those four on the three sets. Whisper turbo is lowest of them on both SPRING sets
  (21.4 / 36.3 / 36.1 %) and Rumble-2-Flash bn on Vaani (18.9 / 37.7 / 37.2 %);
  Voxtral Mini reads 22.1 / 36.9 / 40.0 %, Granite Speech 22.5 / 39.2 / 38.1 % and Rumble-2-Flash
  22.9 / 37.8 / 37.4 %. Voxtral Mini's
  SPRING R2 score includes three recordings that ran to its 500-token cap repeating one word: they hold 663
  of its 8,143 word errors there (36.8 % without them).
- On Kathbath the order flips back: Conformer Large (9.3 / 8.8 %) and Whisper Medium (9.7 / 9.9 %) lead.
  Conformer Large's card lists Kathbath train and validation; a **U** cell can hide training overlap.
  Known- and unknown-speaker results differ by under a point for every model.
- **IndicVoices conversational**: Indic-Transcribe-core reads 10.8 %, the lowest of all models, and Hima-ASR 13.2 %; Qwen3-ASR reads 11.9 %, the other private models up to 14.0 % (Whistle bn-BD 19.3 % on
  CPU); Conformer Large (29.3 %, the one **N** cell) emitted 1 empty hypothesis on the cleaned subset and
  Wav2Vec2 11.
- SPRING's 36–47 % WER overstates the real error rate: about half its references contain English words
  in Latin script, and no model reproduced them: no other model emitted a single Latin-script word, and
  Whistle bn-BD only leaks English fragments from its English base model (26 of 1,000 R1 and 18 of 1,000 R2
  transcripts on CPU, 18 and 15 on the A100, such as "aren" or "minutes"), which count as errors. On the
  Latin-free half the other private models read 31.5–37.7 % and `ehzawad/stt_bn_fastconformer_ctc`
  35.4 / 35.1 %.

## FLEURS Bengali test (733 of 920 utterances scored)

The familiar benchmark, for comparison with published numbers. The cleaning rule removes the 187
recordings whose references write numbers as digits.

| Model | Checkpoint | Decoded with | WER (95% CI) | CER | ms/clip | Params |
|---|---|---|---|---|---:|---:|
| Indic-Transcribe-core | [`bodhan-ai/indic-transcribe-core`](https://huggingface.co/bodhan-ai/indic-transcribe-core) | transformers | **10.81%** [9.85–11.79] | 2.36% | 871 (A6000) | 1,222.6M |
| Conformer Large | `hishab/titu_stt_bn_conformer_large` | NeMo, CTC | 10.83% [9.83–11.87] | 2.20% | 87 | 121.5M |
| Canary 1B v2 bn-BD ‡ | `ehzawad/canary-1b-v2-bn-BD` | NeMo | 11.58% [10.60–12.60] | 2.68% | 485 | 957.3M |
| Qwen3-ASR 1.7B bn-BD ‡ | `ehzawad/Qwen3-ASR-1.7B-bn-BD` | vLLM | 11.86% [10.88–12.87] | 2.78% | 656 | 2,038M |
| Voxtral Mini bn-BD ‡ | `ehzawad/Voxtral-Mini-3B-2507-bn-BD` | vLLM | 12.08% [11.05–13.11] | 2.83% | 438 | 4,676M |
| Whisper turbo bn-BD ‡ | `ehzawad/whisper-large-v3-turbo-bn-BD` | vLLM | 12.39% [11.25–13.62] | 3.19% | 700 | 808.9M |
| Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn) | retired, removed from the Hub | vLLM | 12.73% [11.75–13.74] | 2.94% | — | 415.0M |
| Rumble-2-Flash bn ‡ | [`ehzawad/Rumble-2-Flash-bn`](https://huggingface.co/ehzawad/Rumble-2-Flash-bn) | vLLM | 12.80% [11.75–13.86] | 2.93% | 66 (A100-80GB) | 423.4M |
| FastConformer hybrid bn-BD ‡ | `ehzawad/fastconformer-hybrid-rnnt-ctc-large-bn-BD` | NeMo, RNN-T | 12.83% [11.84–13.86] | 2.98% | 102 | 114.7M |
| Granite Speech 5.0 2B bn-BD ‡ | `ehzawad/granite-speech-5.0-2b-bn-BD` | vLLM | 13.49% [12.46–14.55] | 3.24% | 961 | 2,313M |
| Hima-ASR | [`Prahaladha/hima-asr`](https://huggingface.co/Prahaladha/hima-asr) | transformers | 13.57% [12.49–14.68] | 3.30% | 809 (A6000) | 459.6M |
| Whisper Medium | `SayedShaun/bengali-whisper-medium` | vLLM | 13.90% [12.77–15.04] | 3.17% | 304 | 763.9M |
| **ehzawad FastConformer-CTC** | `ehzawad/stt_bn_fastconformer_ctc` | NeMo, CTC | 14.63% [13.50–15.78] | 3.47% | 88 | 115.6M |
| Whistle bn-BD ‡ (55M, CPU engine) | `ehzawad/whistle-bn-BD` | needle engine, CPU | 16.36% [15.20–17.57] | 4.27% | 578 (CPU) | 57.2M |
| Whistle bn-BD ‡ (55M, A100, greedy) | `ehzawad/whistle-bn-BD` | JAX, A100-80GB | 18.08% [16.48–20.06] | 6.04% | 139 | 57.2M |
| Wav2Vec2 | `SayedShaun/bangla-wave2vec2-unigram` | PyTorch, CTC | 18.25% [17.08–19.43] | 4.08% | 56 | 315.5M |

Greedy decoding, batch 1, no external language model (Whistle bn-BD on CPU: its engine's own decoding).
No clip failed and no hypothesis came back empty for any model. The recommended decodings of Rumble-2-Flash bn-BD
and Rumble-2-Flash bn return the same transcripts on this split as plain greedy, so each has one row here.
`ms/clip` is the mean single-clip latency over the 920 test recordings on the A100 (the Colab A100-SXM4-40GB;
Granite Speech bn-BD on another A100-SXM4-40GB card; Whistle bn-BD on an
A100-SXM4-80GB, plus its CPU row; Hima-ASR and Indic-Transcribe-core on an RTX A6000, a slower card, so their cells are not comparable with the A100 rows; see [Indic-Transcribe-core and Hima-ASR](#indic-transcribe-core-and-hima-asr);
Rumble-2-Flash bn on an A100-SXM4-80GB, the same chip with more memory, in a separate timing run). Rumble-2-Flash bn-BD's
timing on an A100-SXM4-40GB is being measured with the same harness; its cells read "—" until that run is in:

| Model | mean ms/clip | median | p95 |
|---|---:|---:|---:|
| Wav2Vec2 | 56 | 54 | 86 |
| Rumble-2-Flash bn ‡, A100-SXM4-80GB | 66 | 63 | 95 |
| Conformer Large (hishab) | 87 | 83 | 96 |
| ehzawad FastConformer-CTC | 88 | 84 | 98 |
| FastConformer hybrid bn-BD ‡ | 102 | 98 | 119 |
| Whistle bn-BD ‡ (55M), A100-80GB, JAX | 139 | 131 | 235 |
| Whisper Medium | 304 | 288 | 461 |
| Voxtral Mini bn-BD ‡ | 438 | 420 | 680 |
| Canary 1B v2 bn-BD ‡ | 485 | 463 | 740 |
| Qwen3-ASR 1.7B bn-BD ‡ | 656 | 621 | 1,028 |
| Whisper turbo bn-BD ‡ | 700 | 666 | 1,108 |
| Hima-ASR, RTX A6000, transformers | 809 | 760 | 1,294 |
| Indic-Transcribe-core, RTX A6000, transformers | 871 | 827 | 1,385 |
| Granite Speech 5.0 2B bn-BD ‡ | 961 | 911 | 1,485 |
| Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn) | — | — | — |
| Whistle bn-BD ‡ (55M), CPU engine, one core | 578 | 530 | 1,012 |

These numbers time the configured pipelines, not the models in isolation:

- vLLM 0.31 (torch 2.13, CUDA graphs) for Voxtral Mini, Whisper Medium, Whisper turbo, Qwen3-ASR,
  Granite Speech and Rumble-2-Flash; NeMo 2.7.3 or PyTorch (torch 2.11) for the rest, except Hima-ASR and
  Indic-Transcribe-core: Hugging Face transformers 5.23 (torch 2.11), their documented runtime. Whistle bn-BD on the
  A100: JAX 0.12 with XLA, see [On-device model: Whistle bn-BD](#on-device-model-whistle-bn-bd).
- The CTC and RNN-T models emit a whole piece in one pass; the others generate text token by token, so
  their time grows with the length of what was said.
- A few milliseconds apart is not an established ordering, and p95 is variation across clips, not
  uncertainty in the mean.

**Test split only.** The 402 FLEURS validation recordings are excluded for every model.

Paired comparisons for `ehzawad/stt_bn_fastconformer_ctc` on this split: +0.74 points behind Whisper
Medium [+0.04, +1.42] at 3.5× its speed; +3.81 points behind Conformer Large [+3.03, +4.54].

Voxtral Mini bn-BD ‡ on this split is not separable from Canary (+0.50 [−0.15, +1.16]), Qwen3-ASR
(+0.22 [−0.39, +0.83]), Whisper turbo (−0.31 [−1.13, +0.45]) or Rumble-2-Flash (−0.65 [−1.29, +0.01]); it is
higher than Conformer Large (+1.25 [+0.48, +2.01]) and lower than the hybrid FastConformer
(−0.75 [−1.41, −0.09]), Granite Speech (−1.41 [−2.16, −0.68]), Whisper Medium (−1.82 [−2.57, −1.07]), the
ehzawad CTC model (−2.55 [−3.28, −1.82]) and Wav2Vec2.

Granite Speech bn-BD ‡ on this split is lower than the ehzawad CTC model (−1.14 [−1.82, −0.47]), not
separable from Whisper Medium (−0.41 [−1.14, +0.31]), and higher than the private fine-tunes other than
Whistle, from the hybrid FastConformer (+0.66 [+0.01, +1.29]) and Rumble-2-Flash (+0.76 [+0.09, +1.43]) to
Canary (+1.91 [+1.29, +2.55]), and than Conformer Large (+2.66 [+1.92, +3.40]).

Rumble-2-Flash bn-BD ‡ on this split (the same transcripts under both decodings) is not separable from the
hybrid FastConformer (−0.10 [−0.68, +0.48]), Whisper turbo (+0.34 [−0.48, +1.10]) or Voxtral Mini
(+0.65 [−0.01, +1.29]); it is lower than Granite Speech (−0.76 [−1.43, −0.08]), Whisper Medium
(−1.16 [−1.85, −0.45]), the ehzawad CTC model (−1.90 [−2.57, −1.23]), Wav2Vec2 and both Whistle rows, and
higher than Qwen3-ASR (+0.88 [+0.27, +1.47]), Canary (+1.15 [+0.58, +1.71]) and Conformer Large
(+1.90 [+1.21, +2.58]).

## Paired comparisons

Each model minus the model with the lowest WER among the others on each cleaned set, on the same recordings
(WER points, 95 % reference-clustered bootstrap, 10,000 draws; pointwise, not adjusted for multiple
comparisons). Every pair is in `paired` in `outputs_clean/summary_clean.json`.

**Voxtral Mini bn-BD ‡:**

| Set | Voxtral Mini | Best other model | Voxtral Mini minus it, WER points (95% CI) |
|---|---:|---|---|
| FLEURS test | 12.08% | Indic-Transcribe-core (Bodhan AI) 10.81% | +1.27 [+0.56, +1.99], higher |
| Vaani test | 22.08% | Rumble-2-Flash bn ‡ (plain greedy) 18.89% | +3.19 [+2.24, +4.14], higher |
| SPRING-INX R1 eval | 36.87% | Indic-Transcribe-core (Bodhan AI) 33.40% | +3.48 [+2.93, +4.03], higher |
| SPRING-INX R2 eval | 40.01% | Indic-Transcribe-core (Bodhan AI) 32.87% | +7.13 [+4.00, +11.24], higher |
| Kathbath (known spk) | 10.77% | Conformer Large (hishab) 9.33% | +1.44 [+0.77, +2.12], higher |
| Kathbath (unknown spk) | 10.82% | Conformer Large (hishab) 8.79% | +2.03 [+1.37, +2.71], higher |
| IndicVoices conversational | 13.34% | Indic-Transcribe-core (Bodhan AI) 10.80% | +2.54 [+1.95, +3.16], higher |
| SUBAK.KO test | 5.42% | Canary 1B v2 bn-BD ‡ 5.57% | −0.14 [−0.53, +0.24], inconclusive |
| BanSpeech | 19.24% | Indic-Transcribe-core (Bodhan AI) 16.47% | +2.77 [+1.79, +3.74], higher |
| Common Voice 17 test | 10.32% | Conformer Large (hishab) 7.35% | +2.97 [+2.24, +3.70], higher |
| Ben-10 validation (dialects) | 69.97% | FastConformer hybrid bn-BD ‡ 60.91% | +9.07 [+4.88, +13.96], higher |

**Granite Speech 5.0 2B bn-BD ‡:**

| Set | Granite Speech | Best other model | Granite Speech minus it, WER points (95% CI) |
|---|---:|---|---|
| FLEURS test | 13.49% | Indic-Transcribe-core (Bodhan AI) 10.81% | +2.68 [+1.94, +3.43], higher |
| Vaani test | 22.52% | Rumble-2-Flash bn ‡ (plain greedy) 18.89% | +3.63 [+2.63, +4.61], higher |
| SPRING-INX R1 eval | 39.15% | Indic-Transcribe-core (Bodhan AI) 33.40% | +5.75 [+5.11, +6.41], higher |
| SPRING-INX R2 eval | 38.08% | Indic-Transcribe-core (Bodhan AI) 32.87% | +5.21 [+4.59, +5.86], higher |
| Kathbath (known spk) | 11.72% | Conformer Large (hishab) 9.33% | +2.38 [+1.68, +3.09], higher |
| Kathbath (unknown spk) | 11.46% | Conformer Large (hishab) 8.79% | +2.68 [+1.99, +3.37], higher |
| IndicVoices conversational | 14.04% | Indic-Transcribe-core (Bodhan AI) 10.80% | +3.24 [+2.59, +3.88], higher |
| SUBAK.KO test | 6.23% | Voxtral Mini bn-BD ‡ 5.42% | +0.81 [+0.19, +1.58], higher |
| BanSpeech | 22.91% | Indic-Transcribe-core (Bodhan AI) 16.47% | +6.44 [+5.34, +7.54], higher |
| Common Voice 17 test | 10.99% | Conformer Large (hishab) 7.35% | +3.65 [+2.90, +4.40], higher |
| Ben-10 validation (dialects) | 69.39% | FastConformer hybrid bn-BD ‡ 60.91% | +8.48 [+7.12, +9.98], higher |

**Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn):**

| Set | Rumble-2-Flash | Best other model | Rumble-2-Flash minus it, WER points (95% CI) |
|---|---:|---|---|
| FLEURS test | 12.73% | Indic-Transcribe-core (Bodhan AI) 10.81% | +1.92 [+1.23, +2.62], higher |
| Vaani test | 22.85% | Rumble-2-Flash bn ‡ (plain greedy) 18.89% | +3.97 [+3.02, +4.93], higher |
| SPRING-INX R1 eval | 37.82% | Indic-Transcribe-core (Bodhan AI) 33.40% | +4.42 [+3.84, +5.03], higher |
| SPRING-INX R2 eval | 37.37% | Indic-Transcribe-core (Bodhan AI) 32.87% | +4.50 [+3.98, +5.04], higher |
| Kathbath (known spk) | 11.82% | Conformer Large (hishab) 9.33% | +2.48 [+1.80, +3.18], higher |
| Kathbath (unknown spk) | 11.43% | Conformer Large (hishab) 8.79% | +2.64 [+1.96, +3.32], higher |
| IndicVoices conversational | 13.28% | Indic-Transcribe-core (Bodhan AI) 10.80% | +2.48 [+1.86, +3.10], higher |
| SUBAK.KO test | 7.21% | Voxtral Mini bn-BD ‡ 5.42% | +1.79 [+1.34, +2.28], higher |
| BanSpeech | 20.66% | Indic-Transcribe-core (Bodhan AI) 16.47% | +4.19 [+3.17, +5.21], higher |
| Common Voice 17 test | 11.14% | Conformer Large (hishab) 7.35% | +3.79 [+3.01, +4.54], higher |
| Ben-10 validation (dialects) | 81.90% | FastConformer hybrid bn-BD ‡ 60.91% | +20.99 [+13.70, +28.98], higher |

With its recommended decoding (every pair in `summary_clean.json`), Rumble-2-Flash is still higher than the best
other model on every set; on Ben-10 the gap narrows to +2.99 [+2.20, +3.82] points.

**Rumble-2-Flash bn ‡:**

| Set | Rumble-2-Flash bn | Best other model | Rumble-2-Flash bn minus it, WER points (95% CI) |
|---|---:|---|---|
| FLEURS test | 12.80% | Indic-Transcribe-core (Bodhan AI) 10.81% | +2.00 [+1.34, +2.62], higher |
| Vaani test | 18.89% | Hima-ASR (Prahaladha) 19.67% | −0.78 [−1.58, +0.04], inconclusive |
| SPRING-INX R1 eval | 37.72% | Indic-Transcribe-core (Bodhan AI) 33.40% | +4.32 [+3.75, +4.91], higher |
| SPRING-INX R2 eval | 37.19% | Indic-Transcribe-core (Bodhan AI) 32.87% | +4.32 [+3.80, +4.85], higher |
| Kathbath (known spk) | 11.97% | Conformer Large (hishab) 9.33% | +2.63 [+1.95, +3.33], higher |
| Kathbath (unknown spk) | 11.36% | Conformer Large (hishab) 8.79% | +2.58 [+1.90, +3.27], higher |
| IndicVoices conversational | 13.82% | Indic-Transcribe-core (Bodhan AI) 10.80% | +3.02 [+2.44, +3.61], higher |
| SUBAK.KO test | 15.64% | Voxtral Mini bn-BD ‡ 5.42% | +10.22 [+9.45, +11.02], higher |
| BanSpeech | 22.09% | Indic-Transcribe-core (Bodhan AI) 16.47% | +5.62 [+4.49, +6.78], higher |
| Common Voice 17 test | 10.51% | Conformer Large (hishab) 7.35% | +3.17 [+2.50, +3.83], higher |
| Ben-10 validation (dialects) | 67.37% | FastConformer hybrid bn-BD ‡ 60.91% | +6.46 [+2.21, +11.54], higher |

With its recommended decoding (every pair in `summary_clean.json`), Rumble-2-Flash bn is inside the interval of the
best other model on Vaani (−0.78 [−1.58, +0.04] points against Hima-ASR) and higher on the others except Ben-10, where it is also inside the interval: −0.22
[−1.10, +0.74] points against the FastConformer hybrid.

## Two-model comparison on one GPU

Voxtral Mini bn-BD ‡ and Qwen3-ASR 1.7B bn-BD ‡ were decoded together on 20 Nov 2026, set by set, with the
same harness and checkpoints (vLLM 0.31, torch 2.13; greedy, batch 1, one model resident at a time): once on
an A100-SXM4-40GB (FLEURS and the four Bangladeshi sets on one card, the six Indian sets on a second card of
the same model) and once on one B200. The Voxtral Mini re-run on the A100 gives its published WER on every set
(average 22.81 %). The Qwen3-ASR re-run averages 21.89 % against the published 21.94 %; single sets move
where a few clips run to the token cap (SUBAK.KO 6.18 % here, 7.16 % above; Ben-10 64.03 % against 63.39 %).

Each cell is the WER on the cleaned subset and the mean time per clip over the set's clips (FLEURS: the 920
test recordings). Tokens per clip: mean tokens in a FLEURS test transcript under the model's own tokenizer.
ms per token: the slope of a least-squares fit of each FLEURS test clip's time against its output tokens.

**A100-SXM4-40GB:**

| Set | Voxtral Mini bn-BD ‡ | Qwen3-ASR 1.7B bn-BD ‡ |
|---|---:|---:|
| FLEURS test | 12.08% · 409 ms | 11.85% · 624 ms |
| SUBAK.KO test | 5.42% · 463 ms | 6.18% · 670 ms |
| BanSpeech | 19.24% · 179 ms | 19.27% · 239 ms |
| Common Voice 17 test | 10.32% · 211 ms | 9.97% · 315 ms |
| Ben-10 validation (dialects) | 69.97% · 901 ms | 64.03% · 1,077 ms |
| Vaani test | 22.08% · 216 ms | 22.61% · 304 ms |
| SPRING-INX R1 eval | 36.87% · 383 ms | 37.55% · 533 ms |
| SPRING-INX R2 eval | 40.01% · 405 ms | 36.84% · 552 ms |
| Kathbath (known spk) | 10.77% · 264 ms | 10.25% · 365 ms |
| Kathbath (unknown spk) | 10.82% · 264 ms | 10.39% · 366 ms |
| IndicVoices conversational | 13.34% · 268 ms | 11.89% · 370 ms |
| **Average, 11 sets** | **22.81% · 360 ms** | **21.89% · 492 ms** |
| Clips at the token cap | 21 | 25 |
| Tokens per FLEURS test clip | 51 | 135 |
| ms per token (fit, FLEURS test) | 7.46 | 4.33 |

**B200:**

| Set | Voxtral Mini bn-BD ‡ | Qwen3-ASR 1.7B bn-BD ‡ |
|---|---:|---:|
| FLEURS test | 12.09% · 140 ms | 11.78% · 245 ms |
| SUBAK.KO test | 5.46% · 156 ms | 6.66% · 262 ms |
| BanSpeech | 19.28% · 66 ms | 19.27% · 98 ms |
| Common Voice 17 test | 10.26% · 77 ms | 9.94% · 127 ms |
| Ben-10 validation (dialects) | 68.49% · 289 ms | 64.04% · 412 ms |
| Vaani test | 22.14% · 78 ms | 22.61% · 123 ms |
| SPRING-INX R1 eval | 36.91% · 130 ms | 37.60% · 209 ms |
| SPRING-INX R2 eval | 40.13% · 136 ms | 36.86% · 216 ms |
| Kathbath (known spk) | 10.79% · 93 ms | 10.31% · 146 ms |
| Kathbath (unknown spk) | 10.87% · 93 ms | 10.34% · 147 ms |
| IndicVoices conversational | 13.36% · 94 ms | 11.92% · 147 ms |
| **Average, 11 sets** | **22.71% · 123 ms** | **21.94% · 194 ms** |
| Clips at the token cap | 19 | 26 |
| Tokens per FLEURS test clip | 51 | 135 |
| ms per token (fit, FLEURS test) | 2.39 | 1.64 |

**What the tables say.**

- **Qwen3-ASR is about a point lower on average.** Its eleven-set average is 0.92 points below Voxtral
  Mini's on the A100 and 0.77 on the B200, and each model's average moves by 0.05–0.10 points between the two
  cards (89–91 % of the scored transcripts are identical). Single sets differ: on the A100 Voxtral Mini is
  lower on four (SUBAK.KO, BanSpeech, Vaani, SPRING R1) and Qwen3-ASR on the other seven.
- **Voxtral Mini is faster on every set on both cards**, 1.4× on the A100 and 1.6× on the B200 on average.
- **Why.** Voxtral Mini's Tekken tokenizer writes a FLEURS test transcript in 51 tokens, Qwen3-ASR's
  tokenizer in 135, so Voxtral Mini generates 2.7× fewer tokens, while each of its output tokens costs 1.7×
  as much time on the A100 and 1.5× on the B200 (the fit slopes); the shorter output wins on both, by more
  on the B200.

Runs: `outputs_compare3/a100/` and `outputs_compare3/b200/`, in the layout of `outputs_fleurs/` and
`outputs_multiset/`. `score_compare3.py` rebuilds
[`outputs_compare3/summary.json`](outputs_compare3/summary.json) from them: per set and model n, WER with a
95 % interval, CER, mean/median/p95 ms per clip and cap hits, the averages, the token counts and fits, and
how many transcripts match across the two GPUs.

## Rumble-2-Flash bn-BD: plain and recommended decoding

Rumble-2-Flash bn-BD ‡ (retired; superseded by Rumble-2-Flash bn; its repository has been removed from the Hub) was decoded on 21 Nov 2026 on an A100-SXM4-80GB with the
harness's `rumble_vllm` backend (vLLM 0.31, greedy, batch 1). It has two rows in the tables above, from the
same accuracy run and the same audio pieces:

- **plain greedy**, the harness protocol every other autoregressive model runs under (at most 500 new tokens
  per piece);
- **recommended decoding**, the decoding guard its model card prescribes: a cap on the new tokens of each piece
  set by the piece's length, and a collapse of any 1-4 word sequence repeated 4 or more times in a row (exact
  rule under [How the comparison was run](#how-the-comparison-was-run)).

WER on the cleaned subsets, and the clips with a piece stopped by the cap (500 tokens for plain greedy, the
length-based cap for the recommended decoding):

| Set | Plain greedy | Recommended decoding | Clips at the cap, plain / recommended |
|---|---:|---:|---:|
| FLEURS test | 12.73% | 12.73% | 0 / 0 |
| SUBAK.KO test | 7.21% | 7.13% | 0 / 0 |
| BanSpeech | 20.66% | 20.73% | 0 / 0 |
| Common Voice 17 test | 11.14% | 11.14% | 0 / 0 |
| Ben-10 validation (dialects) | 81.90% | 63.89% | 22 / 40 |
| Vaani test | 22.85% | 22.85% | 0 / 0 |
| SPRING-INX R1 eval | 37.82% | 37.86% | 0 / 0 |
| SPRING-INX R2 eval | 37.37% | 37.37% | 0 / 0 |
| Kathbath (known spk) | 11.82% | 11.82% | 0 / 0 |
| Kathbath (unknown spk) | 11.43% | 11.43% | 0 / 0 |
| IndicVoices conversational | 13.28% | 13.38% | 0 / 0 |
| **Average, 11 sets** | **24.38%** | **22.76%** | 22 / 40 in all |

- **Ten of the eleven sets** read within 0.1 points under the two decodings: no piece reaches either cap, and
  the collapse changes 15 of their 9,291 transcripts. It removes a short loop (SUBAK.KO 7.21 % → 7.13 %) but
  also shortens a few repetitions that the references contain too (IndicVoices 13.28 % → 13.38 %).
- **Ben-10** is where plain greedy breaks down: 22 recordings run to the 500-token cap, 20 of them repeating a
  word or phrase, and it reads 81.90 % (64.6 % without those 22). The recommended decoding cuts the loops
  (its tighter cap stops 40 clips, and the collapse keeps one copy of each repeat) and reads 63.89 %, 2.99
  points above the hybrid FastConformer's 60.91 %.
- **Speed.** Its time per clip on an A100-SXM4-40GB, the card model most other rows ran on, is being measured
  with the same harness; the speed cells read "—" until that run is in. The accuracy run's per-clip times are
  not a speed measurement and are left out.

## Rumble-2-Flash bn: plain and recommended decoding

[`ehzawad/Rumble-2-Flash-bn`](https://huggingface.co/ehzawad/Rumble-2-Flash-bn) ‡ (public, gated) was decoded on 26 Nov 2026 with the harness's `rumble_vllm` backend
(the same prompt, greedy decoding and text clean-up as Rumble-2-Flash bn-BD) and audio path, at batch 1, on a B200
with vLLM 0.34 rather than the A100 and vLLM 0.31 of the other vLLM rows. The B200 card was shared with other work,
so the run gives accuracy only: its per-clip times are not a speed measurement and are left out (null). Its timing
comes from a separate run of `bench_run.py` (the same backend, weights and plain greedy decoding, vLLM 0.31, batch 1)
alone on an A100-SXM4-80GB: 66 ms per FLEURS test clip (median 63, p95 95). That run scores the same 12.80 % on the
cleaned FLEURS test split (890 of 920 test transcripts identical); its outputs are in
[`outputs_fleurs/_rumble_bn_v2_a100_timing/`](outputs_fleurs/_rumble_bn_v2_a100_timing/). Like
Rumble-2-Flash bn-BD it has two rows from one accuracy run and the same audio pieces:

- **plain greedy**, the harness protocol (at most 500 new tokens per piece);
- **recommended decoding**: at most ⌈5.252 + 6.597825 × s⌉ new tokens for a piece of s seconds (the duration rule of
  Rumble-2-Flash bn-BD's guard, for this model's tokenizer), then the same `collapse_repeats` of any 1-4 word sequence
  repeated 4 or more times in a row; pieces joined with a space.

WER on the cleaned subsets, and the clips with a piece stopped by the cap:

| Set | Plain greedy | Recommended decoding | Clips at the cap, plain / recommended |
|---|---:|---:|---:|
| FLEURS test | 12.80% | 12.80% | 0 / 0 |
| SUBAK.KO test | 15.64% | 15.64% | 0 / 0 |
| BanSpeech | 22.09% | 22.14% | 0 / 0 |
| Common Voice 17 test | 10.51% | 10.51% | 0 / 0 |
| Ben-10 validation (dialects) | 67.37% | 60.69% | 10 / 12 |
| Vaani test | 18.89% | 18.89% | 0 / 1 |
| SPRING-INX R1 eval | 37.72% | 37.75% | 0 / 0 |
| SPRING-INX R2 eval | 37.19% | 37.21% | 0 / 0 |
| Kathbath (known spk) | 11.97% | 11.97% | 0 / 0 |
| Kathbath (unknown spk) | 11.36% | 11.36% | 0 / 0 |
| IndicVoices conversational | 13.82% | 13.94% | 0 / 0 |
| **Average, 11 sets** | **23.58%** | **22.99%** | 10 / 13 in all |

- Nine of the eleven sets read within 0.1 points under the two decodings. On Ben-10, plain greedy runs
  10 recordings to the 500-token cap and reads 67.37 %; the recommended decoding reads 60.69 %.
- Against Rumble-2-Flash bn-BD, recommended decoding on both (paired, same recordings, 95 % reference-clustered
  bootstrap; every pair is in `summary_clean.json`):

| Set | Rumble-2-Flash bn-BD, recommended | Rumble-2-Flash bn, recommended | bn minus bn-BD, WER points (95% CI) |
|---|---:|---:|---|
| FLEURS test | 12.73% | 12.80% | +0.07 [−0.52, +0.67] |
| SUBAK.KO test | 7.13% | 15.64% | +8.51 [+7.78, +9.24] |
| BanSpeech | 20.73% | 22.14% | +1.42 [+0.31, +2.50] |
| Common Voice 17 test | 11.14% | 10.51% | −0.62 [−1.16, −0.09] |
| Ben-10 validation (dialects) | 63.89% | 60.69% | −3.21 [−4.06, −2.30] |
| Vaani test | 22.85% | 18.89% | −3.97 [−4.93, −3.01] |
| SPRING-INX R1 eval | 37.86% | 37.75% | −0.10 [−0.62, +0.40] |
| SPRING-INX R2 eval | 37.37% | 37.21% | −0.16 [−0.66, +0.33] |
| Kathbath (known spk) | 11.82% | 11.97% | +0.15 [−0.39, +0.70] |
| Kathbath (unknown spk) | 11.43% | 11.36% | −0.06 [−0.59, +0.47] |
| IndicVoices conversational | 13.38% | 13.94% | +0.56 [−0.01, +1.12] |
| **Average, 11 sets** | **22.76%** | **22.99%** | +0.24 |

## Indic-Transcribe-core and Hima-ASR

Two public multilingual Indic models were added on 27 Nov 2026:

- [`bodhan-ai/indic-transcribe-core`](https://huggingface.co/bodhan-ai/indic-transcribe-core) (Bodhan AI / AI4Bharat,
  gated; 1,222.6M parameters, the Canary architecture: FastConformer encoder and Transformer decoder), through the
  `IndicTranscribe` wrapper in its repository, as its card prescribes: bf16, `lang="bn"`, native-script mode, greedy, at
  most 512 new tokens per piece (`bench_run.py --kind indic`).
- [`Prahaladha/hima-asr`](https://huggingface.co/Prahaladha/hima-asr) (459.6M parameters; audio encoder from Qwen3-ASR-1.7B,
  text decoder from Gemma 3 270M), through `model.transcribe(..., language="bn", style="native")` with
  `trust_remote_code`, as its card prescribes (`bench_run.py --kind hima`). Its own greedy loop stops a detected
  repetition loop.

Both ran through the harness's audio path (`asr_core.py` pieces staged as PCM16), at batch 1 with one warm-up clip
discarded and CUDA-synchronised per-clip timing, on one RTX A6000 per run under Hugging Face transformers 5.23
(torch 2.11), with the same scorer. The audio was read from local copies, each file checked against the manifests'
SHA-256. No clip failed and no hypothesis came back empty, and neither model wrote a Latin-script word on SPRING.

- **Training data.** Neither card discloses its training data, so every cell is flagged **U**. Both cards report
  results on Kathbath and SPRING-INX test sets, and other splits of Kathbath, SPRING-INX and IndicVoices are common
  Indic training data, so those sets may be in-domain for both models.
- **Latency.** Measured with each model's documented transformers runtime against Rumble-2-Flash bn under vLLM 0.34
  (the harness's `rumble_vllm` backend, plain greedy), re-timed right after each model in the same job on the same RTX A6000,
  over the 10,291 cleaned clips:

| Model | ms per clip | Rumble-2-Flash bn, same card | Ratio |
|---|---:|---:|---:|
| Indic-Transcribe-core | 656 | 62 | 10.6× |
| Hima-ASR | 697 | 67 | 10.4× |

  The ratio compares the shipped runtimes, not the architectures: neither model has a vLLM path, and token-by-token
  decoding in transformers at batch 1 is much slower than in vLLM. Per set the ratio runs from 8.1× to 13.2×
  (Indic-Transcribe-core) and 7.3× to 12.0× (Hima-ASR). The A6000 is slower than the A100 of the other rows, so the
  ms cells are not comparable with theirs.
- **Licences.** Indic-Transcribe-core: the
  [Indic Open Model License v1.0](https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License.md)
  ([plain-language deed](https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License_Deed.md)),
  gated; research and commercial use with attribution, derivatives under the same licence, written approval before
  hosting it as a service for third parties, use restrictions, and a separate licence above 500M monthly users or
  $250M revenue; its base model `nvidia/canary-1b-v2` is CC-BY-4.0. Hima-ASR: Apache-2.0 for its own parts
  ([NOTICE](https://huggingface.co/Prahaladha/hima-asr/blob/main/NOTICE)) and the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms) for its text decoder, a Gemma derivative, including the
  [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).

## On-device model: Whistle bn-BD

`ehzawad/whistle-bn-BD` ‡ is a fine-tune of Cactus Compute's 55M-parameter Whistle (57.2M parameters in this
checkpoint), deployed as a 4-bit `.cact` archive
(30.5 MB) for the cactus-needle engine. The same checkpoint was measured under two runtimes, on 21-22 Oct
2026, and both rows are kept (the numbers in this section are on the full sets, as first reported):

- **A100, JAX, greedy** (`whistle_bn_bd_a100`), comparable with the other A100 rows. The needle engine is
  CPU-only and vLLM does not support Whistle's architecture, so the GPU runtime is needle's own JAX model
  (JAX 0.12, XLA) on one A100-SXM4-80GB (the 40 GB cards were queued for hours), alone on the card. It uses
  the deployed numerics (4-bit weights, 8-bit activations and KV, bfloat16 compute) and the benchmark's
  protocol: greedy, language tag `bn` forced, one clip at a time, the `asr_core.py` pieces staged as PCM16,
  a warm-up clip discarded, each clip timed from audio loading to final text with the audio on node-local
  disk. Every jitted shape is compiled before timing, the encoder input is padded to the next 2 s instead of
  30 s, and the greedy loop runs on the device (one host sync per 64-token decoder bucket); the decoder
  recomputes its prefix at each step, as needle's Whistle has no KV-cache decoding path. A length cap of 12
  tokens per second of audio stops runaway outputs.
- **CPU, needle engine** (`whistle_bn_bd`), the on-device cost: the `.cact` file in the official needle
  engine on one core of an AMD EPYC 9575F, with the engine's own decoding (beam search), language `bn`. Its
  speed is not comparable with the A100 rows.
- **Why the accuracy differs.** Greedy decoding is worse than the engine's beam search for this small model:
  20.75 % against 19.17 % WER on FLEURS and 1.3–5.3 points higher on the other sets, except Ben-10
  (120.9 % against 79.9 %). Much of the gap is runaway repetition: outputs more than 2.5× the reference's
  length number 1 (FLEURS), 8 (SUBAK.KO), 13 and 15 (SPRING R1/R2) and 104 (Ben-10) for greedy on the A100,
  against 0, 2, 2, 6 and 5 for the engine. Without those clips greedy trails the engine by about a point
  (FLEURS 20.26 % against 19.17 %, SUBAK.KO 19.86 % against 18.76 %), a conditional diagnostic; the clips
  stay in both scores. As a check of the GPU runner, a batched greedy decode of the same checkpoint (batch
  32, 30 s padding) gives the identical transcript on 751 of 920 FLEURS clips and 20.27 % WER by the
  bn-whistle scorer, against 20.75 % for the per-clip runner; the other transcripts differ through
  bfloat16 numerics of the different shapes (batch 32 and 30 s against batch 1 and 2 s buckets).
- **Same audio path and scorer** for both: the vendored `asr_core.py` pieces (identical piece counts and
  forced cuts on every clip, checked on import), texts joined with a space, scored by the same
  `bench_score.norm` and jiwer.

## How the comparison was run

- **One GPU, one model resident at a time**, a Colab A100-SXM4-40GB, on 13 Oct 2026 (UTC). The
  official-split runner refuses to start while another compute process holds the card. Every run records
  the card's state before and after. `run_all.sh` lists every decode behind the committed outputs.
  Whistle bn-BD is the exception (an A100-SXM4-80GB and a CPU, 21-22 Oct 2026); its runs
  come from the private bn-whistle repository and were imported with the same checks. Granite Speech bn-BD
  was added on 23 Oct 2026 through `run_all.sh` and the same harness, alone on another A100-SXM4-40GB, in the
  environment of the other vLLM decoders (vLLM 0.31, torch 2.13). Rumble-2-Flash bn-BD was added on 21 Nov
  2026 with the harness's `rumble_vllm` backend and audio path (`run_all.sh`'s `rumble_bn` entry reproduces
  the plain row), alone on an A100-SXM4-80GB, vLLM 0.31 and torch 2.13. Its two rows come from one accuracy
  run, through a runner that imports that backend and the audio path unchanged and changes only the per-piece
  token limit for the recommended-decoding row; that run's per-clip times are not a speed measurement and are
  left out (null). Its weights were read from a local folder whose files are byte-identical to the pinned
  revision (SHA-256 of the weights in its `run_meta.json`).
- Rumble-2-Flash bn was added on 27 Nov 2026 with the harness's `rumble_vllm` backend and audio path, on a B200
  with vLLM 0.34 (shared card, accuracy only). Its plain row is the backend's protocol decode; its recommended-decoding
  row comes from the same runner as Rumble-2-Flash bn-BD's, which changes only the per-piece token limit, with the
  collapse applied afterwards. Its runs read local copies of the audio, each checked against the manifests' SHA-256,
  and record the same piece counts and forced cuts.
- Indic-Transcribe-core and Hima-ASR were added on 27 Nov 2026 with `bench_run.py`'s `indic` and `hima` backends
  (Hugging Face transformers 5.23, the runtime their cards document) and the same audio path, on one RTX A6000 per run.
  The cleaned-subset clips and the remaining clips of each set ran in separate runs on the same GPU model. Their
  checkpoints are pinned in `outputs_fleurs/checkpoint_revisions.json`.
- **One audio path.** `asr_core.py` loads, downmixes and resamples to 16 kHz, cuts the audio at pauses into
  pieces of at most 25 s and stages them as PCM16; every backend reads those staged files. The nine models'
  runs record identical piece counts and forced cuts on all 11,322 clips, and so do Granite Speech's.
  Granite Speech read local copies of the audio, checked against the manifests' SHA-256; 26 Kathbath
  recordings (18 known-speaker, 8 unknown-speaker) could not be rebuilt bit-exactly from the source archive
  (same duration, different PCM samples), so it decoded those local conversions; its two Kathbath
  `run_meta.json` files list them. Rumble-2-Flash also read local copies, each checked against the
  manifests' SHA-256 before decoding, and its runs record the same piece counts and forced cuts.
- **One scorer.** `bench_score.norm` strips punctuation to word boundaries and applies Unicode NFC before
  WER/CER. NFC is not cosmetic: Bengali writes য়, ড় and ঢ় either precomposed or as base + nukta.
  - The FLEURS references and the NeMo models use the decomposed form; Whisper and wav2vec2 use the
    precomposed one.
  - Without NFC, every such character scores as a substitution: on the full FLEURS test split Whisper
    Medium reads 27.9 % instead of 16.2 %.
  - If your own measurement of these models disagrees with a published number by ten points or more, this
    is usually why.
- **Greedy decoding, batch 1, no external LM** for every model (Whistle bn-BD on CPU: its engine's own
  decoding). This is the interactive-latency workload,
  applied identically to every decoder type. Batching would help the autoregressive models far more; it is
  not measured here for anyone.
- **The autoregressive decoders run through vLLM 0.31**, one piece per request, with the prompt vLLM's own
  transcription endpoint builds for each architecture:
  - Voxtral Mini: language `bn`, at most 500 new tokens. Against Hugging Face transformers at batch 1 on six
    FLEURS clips, the text was identical on all six.
  - Whisper Medium and Whisper turbo: decoder prompt `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`,
    up to Whisper's 448 decoder positions.
  - Qwen3-ASR: no forced language, as its card prescribes; the model writes its language tag and vLLM's
    clean-up strips it. At most 500 new tokens.
  - Whisper Medium was first decoded with transformers; under vLLM its FLEURS WER moved from 16.22 % to
    16.24 %, with 882 of 920 transcripts identical.
  - Granite Speech bn-BD: the checkpoint's chat template with an instruction to transcribe Bengali, the
    prompt the fine-tune expects (vLLM's endpoint prompt for this architecture is English-only); at most 25
    new tokens per second of audio plus 16 per piece, a cap chosen on the FLEURS validation split to bound
    greedy repetition loops (references there run at up to 20 tokens per second). On those 402 recordings
    this runner and Hugging Face transformers both read 15.78 % WER.
  - Rumble-2-Flash bn-BD: the model's recommended prompt, the controls `<nodigits><nofiller><verbatim>` in
    the system turn and the forced prefix `language Bengali<asr_text>` after the assistant header (vLLM's
    endpoint prompt for this architecture leaves the language unset and has no controls); at most 500 new
    tokens per piece (the plain row). Against Hugging Face transformers on the first 50 FLEURS test clips, 48
    transcripts were identical.
  - Rumble-2-Flash bn: the same prompt and post-processing as Rumble-2-Flash bn-BD; its recommended decoding
    caps a piece of s seconds at ⌈5.252 + 6.597825 × s⌉ new tokens, then applies the same collapse.
  - Rumble-2-Flash bn-BD, recommended decoding (its second row): the decoding guard its model card
    prescribes, a model-specific length cap like Granite Speech's plus a repeat collapse. At most
    ⌈5.51 + 6.9219375 × s⌉ new tokens for a piece of s seconds; then, in each piece's text, any sequence of 1 to
    4 words repeated 4 or more times in a row is kept once (the card's `collapse_repeats`), and the pieces are
    joined with a space. It changes 82 of the 10,291 scored transcripts (67 of
    them on Ben-10) and no FLEURS test transcript. No other model gets the collapse, though it would also
    shorten their runaway outputs (Voxtral Mini's on SPRING R2 and Ben-10, for example). Its
    `predictions.json` keeps each piece's raw text and finish reason, so the collapse can be re-applied.
- **Canary** runs in NeMo as Bengali-to-Bengali transcription without the punctuation flag (`pnc="no"`),
  beam size 1; the **hybrid FastConformer** with its default RNN-T decoder (greedy).
- **Timing.** One warm-up clip is discarded. Each clip is then timed between CUDA synchronisations, with
  `asr_core` loading, chunking and staging included and model startup excluded. Runs were niced. Other
  activity on the VM during the runs was limited to brief checks over SSH (log tails, a few seconds of
  scoring) and a 10-minute mirror of finished outputs to Google Drive; its effect was not measured.
- **Every scored clip counts.** The cleaned-subset rule removes clips by their duration and reference only,
  never by a model's output, and the same clips are scored for every model. No model raised on a clip. Empty
  hypotheses and runaway outputs stay in the denominator as full errors.
- **Checkpoints pinned** by commit hash in `outputs_fleurs/checkpoint_revisions.json`. The Hub histories of
  `ehzawad/canary-1b-v2-bn-BD` and `ehzawad/fastconformer-hybrid-rnnt-ctc-large-bn-BD` were later squashed to
  one commit, so their pins name the squashed revisions. Each `.nemo` there holds the same members, byte for
  byte, as at the revision recorded in the runs' `run_meta.json` files. `ehzawad/Rumble-2-Flash-bn` is
  pinned at its current revision, whose weights have the SHA-256 recorded in its runs' `run_meta.json` files. The
  retired Rumble-2-Flash bn-BD keeps the revision and SHA-256 of its last decode for the record; its repository has been
  removed from the Hub.
- **Intervals** are 95 % bootstraps over distinct references, because several speakers may read the same
  sentence. That matters on FLEURS (349 distinct sentences over 920 recordings). In the 1,000-utterance
  subsets the references are nearly all distinct, except IndicVoices conversational (871), whose short
  replies repeat. There the two kinds of interval barely differ.

## Limitations

- FLEURS, Kathbath and SUBAK.KO's studio part are read speech; Vaani, SPRING, IndicVoices conversational
  and BanSpeech are largely spontaneous. There is no telephony and no long-form recording.
- Seven of the eleven sets are Indian Bengali. SUBAK.KO, BanSpeech and Ben-10 are Bangladeshi; Common
  Voice records no speaker region. Ben-10 is its validation split, as its test split is private.
- Speed is per-clip latency at batch 1 on one GPU model (Whistle bn-BD: an A100 80 GB card, the same chip with
  more memory; the two-model comparison adds one B200; Hima-ASR and Indic-Transcribe-core: an RTX A6000), from one pass per model and set. Rumble-2-Flash bn-BD's
  timing on an A100-SXM4-40GB is still being measured (Rumble-2-Flash bn's ran on an A100-SXM4-80GB).
  Throughput under load, batched decoding and CPU inference (except Whistle bn-BD's CPU row) are not
  measured.
- Cell intervals on the 1,000-utterance subsets run from about ±0.7 points (Kathbath) to ±1.5 points
  (Vaani, SPRING, IndicVoices). A few cells are wider where a handful of runaway outputs carry many errors
  (Voxtral Mini's SPRING R2 and Ben-10, Canary's Ben-10, Qwen3-ASR's SUBAK.KO, Rumble-2-Flash bn-BD's and Rumble-2-Flash bn's
  Ben-10 under plain greedy decoding, greedy Whistle's SUBAK.KO, BanSpeech, Common Voice and SPRING).
  Differences inside an interval are not differences.
- Training provenance is only as good as the model cards; a **U** flag means it could not be established
  either way. Hima-ASR's and Indic-Transcribe-core's cards do not list their training data, so Kathbath, SPRING-INX and
  IndicVoices may be in-domain for them.

## Reproducing this

```bash
python -m venv venv && venv/bin/pip install -r requirements.txt
python build_eval.py                              # FLEURS bn_in test + validation -> eval_manifest.json, eval_fleurs_bn/
python build_multiset_bd.py --out <subset audio dir>   # SUBAK.KO, BanSpeech, Common Voice 17, Ben-10
# every model on FLEURS and the ten subsets, one at a time -> outputs_fleurs/, outputs_multiset/
BENCH_GPU=<GPU UUID> BENCH_PY=venv/bin/python BENCH_PY_VLLM=<python with vllm[audio]==0.31.0> \
  FLEURS_ASSETS=. MULTISET_ASSETS=<subset audio dir> ./run_all.sh
python bench_score.py && python clean_split_table.py
python score_multiset.py
python score_clean.py                             # the cleaned subsets: every table in this README
python score_compare3.py                          # the two-model comparison -> outputs_compare3/summary.json
python make_report.py                             # -> asr_benchmark.pdf
```

- `MULTISET_ASSETS/<set>/eval_manifest.local.json` lists the same rows as `multiset/<set>/eval_manifest.json`,
  with local paths. `bench_run_set.py` checks every file's SHA-256 before decoding.
- `MODELS="..."` limits `run_all.sh` to some models. The ‡ models are private or gated: they need a Hugging
  Face token with access, and Voxtral Mini also `VOXTRAL_MINI=<local snapshot of the model>`.
- `score_compare3.py` counts output tokens with each model's tokenizer from the Hub (access needed) or from
  `--tokenizer <label>=<local dir>`; `--keep-tokens` keeps the committed counts.
- `run_all.sh` skips a run whose `run_meta.json` exists and never overwrites one.

Subset sampling: seed 20260915, proportional stratification (Vaani by state/district, SPRING by
Latin/no-Latin reference, Kathbath by speaker gender, IndicVoices by scenario, SUBAK.KO by corpus folder,
BanSpeech by domain, Common Voice by the gender field, Ben-10 by district). The subset audio is not
redistributed here; `multiset/*/eval_manifest.json` lists every selected utterance with its SHA-256 so a
rebuild can be verified.

## The web demo

`app.py` serves `ehzawad/stt_bn_fastconformer_ctc` behind a Gradio UI: record from the
microphone or upload a file, get Bengali text back. It shares `asr_core.py` with the benchmark,
so the demo and the measured numbers use the same audio handling.

```bash
./run.sh --daemon    # background, logs to service.log
./run.sh --stop
```

- Serves over HTTPS when `certs/cert.pem` and `certs/key.pem` exist. Browsers block microphone
  access on plain HTTP except on `localhost`.
- There is no authentication. Anyone who can reach the port can use it.

## Files

```
asr_benchmark.pdf        the report (full sets, without Granite Speech; page 4: the two-model comparison)
asr_core.py              the single audio path shared by demo and benchmark
backends.py              model loading for NeMo, wav2vec2 CTC and Whisper seq2seq
bench_run.py             one model over the FLEURS set, batch 1, timed; backends for NeMo, Canary, wav2vec2,
                         Whisper (transformers and vLLM), Voxtral, Qwen3-ASR, Granite Speech and
                         Rumble-2-Flash (vLLM), and Hima-ASR and Indic-Transcribe-core (transformers)
bench_run_set.py         the same backends over any eval manifest (the subset runs)
build_multiset_bd.py     the SUBAK.KO, BanSpeech, Common Voice 17 and Ben-10 subsets
bench_score.py           predictions -> WER/CER with bootstrap intervals -> summary.json
clean_split_table.py     the FLEURS test-split table with paired deltas (full split)
score_multiset.py        the subset tables, diagnostics, and Voxtral Mini's paired comparisons (full subsets)
score_clean.py           the cleaned-subset rule, its clip lists and every table in this README
clean_subsets/           the exact clips scored and removed on each of the eleven sets
outputs_clean/           summary_clean.json: cleaned-subset scores, intervals, ranks and paired comparisons
score_compare3.py        the two-model comparison -> outputs_compare3/summary.json
outputs_compare3/        Voxtral Mini and Qwen3-ASR runs on one A100 (a100/) and one B200 (b200/)
run_all.sh               every run, one model at a time, GPU pinned by UUID
make_report.py           summaries -> asr_benchmark.pdf
bench_server.py          HTTP wrapper to run any of these checkpoints
app.py, run.sh           the interactive web demo
build_eval.py, prove_audio_path.py, eval_manifest.json   the FLEURS evaluation set
multiset/                the subsets with per-file SHA-256
outputs_fleurs/          FLEURS predictions, run metadata, summaries
outputs_multiset/        subset predictions, run metadata, summary
requirements.txt         pinned environment for the NeMo and PyTorch models
```

Not included: model checkpoints, the built evaluation sets, and the virtualenvs.

## Attribution and licences

- Evaluation data:
  - [FLEURS](https://huggingface.co/datasets/google/fleurs) (Google), CC-BY-4.0.
  - [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part) transcription
    part (ARTPARK-IISc), CC-BY-4.0.
  - SPRING-INX R1/R2 (SPRING Lab, IIT Madras), CC-BY-4.0.
  - [Kathbath](https://github.com/AI4Bharat/IndicSUPERB) (AI4Bharat IndicSUPERB), CC0 per its
    release page.
  - [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (AI4Bharat), CC-BY-4.0.
  - [SUBAK.KO](https://huggingface.co/datasets/SUST-CSE-Speech/SUBAK.KO) (Dept. of CSE, SUST), CC-BY-4.0.
  - [BanSpeech](https://huggingface.co/datasets/SUST-CSE-Speech/banspeech) (Dept. of CSE, SUST),
    CC-BY-NC-4.0 per its card metadata (CC-BY-4.0 in its card text).
  - [Common Voice](https://commonvoice.mozilla.org) 17.0 (Mozilla), CC0, read from the
    `fixie-ai/common_voice_17_0` mirror.
  - [Ben-10](https://huggingface.co/datasets/bengaliAI/Ben-10) (Bengali.AI), CC0.
  - The committed manifests and predictions carry reference transcripts alongside each model's
    hypothesis.
- `hishab/titu_stt_bn_conformer_large`: Hishab.
- [`bodhan-ai/indic-transcribe-core`](https://huggingface.co/bodhan-ai/indic-transcribe-core): Bodhan AI / AI4Bharat,
  [Indic Open Model License v1.0](https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License.md)
  (gated); base model `nvidia/canary-1b-v2`, NVIDIA, CC-BY-4.0.
- [`Prahaladha/hima-asr`](https://huggingface.co/Prahaladha/hima-asr): Apache-2.0 for its own parts, plus the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms) for its Gemma 3 270M-derived decoder; audio encoder from
  `Qwen/Qwen3-ASR-1.7B` (Apache-2.0).
- `SayedShaun/bengali-whisper-medium` (mirror of tugstugi's Bengali.AI competition model),
  `SayedShaun/bangla-wave2vec2-unigram` (mirror of qdv206's).
- `ehzawad/stt_bn_fastconformer_ctc`: a Bengali FastConformer-CTC large, CC-BY-SA-4.0. Base model
  `nvidia/stt_en_fastconformer_ctc_large`, NVIDIA, CC-BY-4.0.
- The private ‡ fine-tunes, under the ehzawad Non-Commercial Model License except where noted:
  - `ehzawad/Voxtral-Mini-3B-2507-bn-BD`, from `mistralai/Voxtral-Mini-3B-2507` (Mistral AI, Apache-2.0).
  - `ehzawad/canary-1b-v2-bn-BD`, from `nvidia/canary-1b-v2` (NVIDIA, CC-BY-4.0).
  - `ehzawad/Qwen3-ASR-1.7B-bn-BD`, from `Qwen/Qwen3-ASR-1.7B` (Qwen team, Alibaba Cloud, Apache-2.0).
  - `ehzawad/whisper-large-v3-turbo-bn-BD`, from `openai/whisper-large-v3-turbo` (OpenAI, MIT).
  - `ehzawad/fastconformer-hybrid-rnnt-ctc-large-bn-BD`, from `nvidia/stt_en_fastconformer_hybrid_large_pc`
    (NVIDIA, CC-BY-4.0).
  - `ehzawad/whistle-bn-BD`, from `Cactus-Compute/whistle` (Cactus Compute, Apache-2.0).
  - `ehzawad/granite-speech-5.0-2b-bn-BD`, from `ibm-granite/granite-speech-5.0-2b` (IBM, Apache-2.0).
  - Rumble-2-Flash bn-BD (retired; superseded by Rumble-2-Flash bn; its repository has been removed from the Hub; 415.0M parameters), from
    `Reson8/Rumble-2-Flash` (Reson8, Apache-2.0; Qwen3-ASR architecture).
  - [`ehzawad/Rumble-2-Flash-bn`](https://huggingface.co/ehzawad/Rumble-2-Flash-bn) (public, gated; 423.4M parameters), from `Reson8/Rumble-2-Flash` (Reson8, Apache-2.0;
    Qwen3-ASR architecture), under the ehzawad Research-Only Non-Commercial Model License 1.0.

Model licences are those of their respective publishers. Check each model card before use.

Author: Emrul Zawad (ehzawad).
