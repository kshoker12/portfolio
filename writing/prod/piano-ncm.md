# 🎹 Bar-Aligned Next-Concept Modeling for Controllable Piano Generation
**Planning music the way a composer does: structure first, detail last**

**Karandeep Shoker**
[LinkedIn](https://www.linkedin.com/in/kshoker12/)

### Quick Access
- **Code and samples:** private repository, available on request (MIDI samples are stored with the request that produced each)
- **Previous work:** [Piano Music Generative Models](https://kshoker12.github.io/portfolio/piano-music-generative-models-final.html) (Transformer, VAE, and hierarchical VAE baselines)

## Abstract

This project adapts Next-Concept Modeling (NCM), a 2026 coarse-to-fine method for text generation, to controllable symbolic piano music. A piece is first compressed by a multiscale residual vector-quantized codec into 12 levels of discrete codes whose spans follow the music's own structure: one code for all 16 bars, then codes for 8-, 4-, 2-, and 1-bar spans, then for slices within each bar, and finally one code per token. A generator then writes the piece the way a composer plans it: it first decides how many tokens each bar holds, then predicts every code of a level at once, from the coarsest level to the finest, in 13 sequential network passes instead of the roughly 1,000 a token-by-token model needs. A Viterbi decoder over the token grammar turns the codec's output into the most likely sequence that is valid music, so every output is playable by construction. A large language model translates a plain-English description into musical settings (key, tempo, meter, chords, dynamics, and five-step levels for activity, texture, register, range, and articulation), which become 5 whole-piece and 9 per-bar controls.

The system is trained on a new corpus of 1.2 billion tokens from seven sources, with every control measured from the music itself. All training ran on free Kaggle T4 GPUs. Control is verified from three angles, here for the final generator: removing the controls raises its loss on the bar-length plan from 1.58 to 4.35 nats, and replacing them with another segment's raises it to 9.46; music generated from validation controls matches the requested attributes 69% of the time against a floor of 19% when nothing is requested; and requested shapes, such as a crescendo or a quiet-loud-quiet arc, are followed bar by bar within one step 94% of the time. A diagnostic separates the two stages: given the true codes of real music, the decoder corrects 0.11% of positions, while given generated codes it corrects 4.9% for the final generator (7.5% after 3,500 steps), which places the remaining roughness in the generator rather than the codec, and shrinks as the generator trains.

**Key results**
- A 12-level codec aligned to bars and bar slices, converged on 524M tokens: 98.6% of real tokens reconstructed exactly, 0.11% of positions needing correction by the grammar.
- A 36.4M-parameter generator with a bar-length plan, per-bar prompt and FiLM conditioning, and grammar-exact decoding, trained on 278M tokens.
- Per-bar control verified on generated music: 69% exact agreement with the request against a 19% floor, 85% within one step.
- Choices made by measurement: teacher-forced accuracy ranked the conditioning variants wrongly, and generating music reversed its verdict on conditioning corruption.
- Text to MIDI in about 3 seconds per 16-bar piece on a laptop CPU.
- Built in 11 days (5 to 15 December 2026): 95 commits, 343 tests, a full specification, and every number traced to a logged run.

## 1 Introduction

### 1.1 Motivation

My previous project ([Piano Music Generative Models](https://kshoker12.github.io/portfolio/piano-music-generative-models-final.html)) compared a plain Transformer decoder, a VAE, and a hierarchical VAE for controllable piano generation. It left three problems open:

1. **The decoder could ignore the latent.** A strong autoregressive decoder predicts the next token well from the tokens before it, so the VAE's global latent had to be protected from posterior collapse with loss tricks (cyclic annealing, free bits, a fixed share of the conditioning vector).
2. **The music was narrow.** Every piece was 8 bars in 4/4, with 4 controllable attributes.
3. **Generation was slow and local.** One token at a time, about 1,000 steps per piece, with no explicit plan for the piece as a whole.

Next-Concept Modeling [1] addresses all three by design. A codec first turns a sequence into a hierarchy of discrete codes, and its decoder reads only those codes, never the tokens, so it cannot ignore them. A generator then predicts the hierarchy one level at a time, from the coarsest concept to the finest, with every code of a level predicted in parallel. NCM was introduced for text, where it matched strong diffusion language models while running 10 to 31 times faster. Music suits it even better than text: it has an explicit, regular hierarchy (pieces, phrases, bars, beats, notes) that a coarse-to-fine model can follow exactly.

### 1.2 Approach

The system has five parts, each specified, built, and tested on its own:

| Part | Role |
|---|---|
| Representation | 520 REMI tokens with real bars, 6 meters, per-beat tempo; 16-bar segments |
| Stage 1: codec | 12 levels of codes, spans aligned to bars and bar slices |
| Stage 2: generator | a bar-length plan, then levels 1 to 12, each predicted in parallel from the controls and the earlier levels |
| Decoding | Viterbi over the token grammar: the most likely valid sequence |
| Text interface | an LLM writes musical words; a fixed mapping turns them into controls |

### 1.3 Contributions

1. **NCM for symbolic music, with musically aligned levels.** The codec's 12 levels follow musical structure (16, 8, 4, 2, and 1 bars, then 2 to 32 slices of a bar, then single tokens) rather than fixed token counts, so the generator plans form before detail. To my knowledge, from a search of the NCM literature (December 2026), this is the first NCM-style generator for music.
2. **A bar-length plan.** Before any notes, the generator predicts how many tokens each bar gets, restricted to lengths a legal bar of the requested meter can have. Every later level then works on a known bar grid.
3. **Grammar-exact decoding.** An exact Viterbi decoder over the token grammar guarantees valid output and yields a clean diagnostic that separates codec errors from generator errors.
4. **Verified fine-grained control through an LLM.** Text becomes 14 controls (9 per bar), and control is measured three independent ways.
5. **Two methodological findings.** Teacher-forced validation accuracy cannot rank conditioning variants of a coarse-to-fine model, and the value of conditioning corruption appears only at sampling time. Both changed which experiments were worth running.
6. **A complete, reproducible pipeline** on free hardware: a 1.2B-token corpus with measured controls, a converged codec, ablations, evaluations, and a text-to-MIDI command.

### 1.4 Document Overview

Section 2 reviews related work. Section 3 describes the data. Sections 4 to 7 describe the codec, the generator, decoding, and the text interface. Section 8 presents the experiments, Section 9 discusses limitations, and Section 10 concludes.

## 2 Related Work

**Next-Concept Modeling.** NCM [1] encodes text with a multiscale residual VQ-VAE and generates one level at a time, all codes of a level in parallel, with block-diagonal attention so each level sees only a prompt and its own inputs. This work keeps NCM's two stages, its residual quantization with nested dropout, its conditioning corruption, and its loss, and changes what a level is (musical spans instead of fixed strides), adds a planning step for bar lengths, adds per-bar conditioning, and adds exact grammar decoding.

**Coarse-to-fine and hierarchical generation.** Residual vector quantization [2, 3] and next-scale prediction in images [4] show that coarse-to-fine discrete hierarchies generate well. In music, Jukebox [5] models raw audio with a three-level hierarchical VQ-VAE and a large prior per level; MusicLM and MusicGen [6, 7] generate audio tokens at scale. These systems are far larger than this one; the difference here is a hierarchy defined by the score's own structure, in the symbolic domain.

**Controllable symbolic generation.** MuseMorphose [8] conditions a Transformer VAE on per-bar attributes; FIGARO [9] generates from fine-grained, bar-level descriptions; MuseCoco [10] turns text into musical attributes and then generates from those attributes, the same two-stage shape as this project's LLM and controls. My previous project used FiLM [11] to inject per-bar attributes into an autoregressive decoder. This work keeps per-bar control and FiLM but moves them into a non-autoregressive, coarse-to-fine generator, and verifies control on generated music rather than only on teacher-forced predictions.

**Representation.** The token vocabulary follows REMI [12], with real bar lines, six felt meters, and a tempo token on every beat.

## 3 Data

### 3.1 Representation

Each piece becomes a sequence over 520 tokens:

| Token | Meaning | Count |
|---|---|---|
| `Bar_m` | a new bar in meter $m$: 2, 3, or 4 beats, each simple or compound | 6 |
| `Beat_n` | a new beat at one of 256 tempos (4 to 1,200 bpm, steps of 2.26%) | 256 |
| `Sub_n` | where in the beat the next notes start (48 steps simple, 72 compound) | 72 |
| `Pitch`, `Velocity`, `Duration` | each note: 88 keys, 32 loudness bins, 64 durations in beats | 184 |
| `PAD`, `BOS` | filler and start | 2 |

Positions are measured inside each beat, so timing survives tempo changes. On the ASAP performances [20], a note's position moves by a median of 1.6 ms (90th percentile 5.6 ms), against a median of 30 ms for the representation in my previous project. Encoding, decoding, and re-encoding is exact on all 1,695 test segments. A bar averages 64 tokens; a 16-bar segment is at most 3,072.

### 3.2 Corpus

Seven sources were combined, each with real beats and bars: score-aligned performances (PianoCoRe [13]), transcribed pop piano (Gangqinpu [14], Pop1K7 [17], POP909 [18]), score collections (PDMX [15], Lakh [16]), and a beat-tracked subset of Aria-MIDI [19]. For the last, a beat and downbeat tracker (Beat This! [21]) was fine-tuned and kept only segments it labelled confidently (22% kept, precision 0.922). Pieces are split by composition: metadata links and audio-free MinHash fingerprints join versions of the same piece, and whole groups go to train, validation, or test (90/5/5).

| Dataset | Train segments | Validation | Test | Train tokens |
|---|---|---|---|---|
| `full` | 1,187,708 | 48,253 | 81,195 | 1.216B |
| `kaggle` (subset for ablations) | 64,488 | 3,180 | 3,572 | 59.3M |

### 3.3 Controls

Every control is measured from the tokens, so training targets and evaluation use one definition.

| Scope | Attribute | Values |
|---|---|---|
| Whole piece | genre, rendition (score or played), beat source | labels |
| Whole piece | key (Krumhansl-Kessler profile correlation [22]) | 24, or ambiguous |
| Whole piece | tempo (median felt bpm) | 8 bins |
| Per bar | meter | 6 |
| Per bar | chord (best of 60 templates: 12 roots by major, minor, diminished, augmented, dominant seventh) | 60, or none |
| Per bar | dynamics (mean velocity) | 6 (pp to ff) |
| Per bar | dynamic spread, activity (onsets per beat), texture (notes per onset), register (mean pitch), range, articulation | 8 equal-frequency bins each |

Two reserved values complete each attribute: unknown (undefined in the data, such as dynamics in a score) and unspecified (not requested). The kept per-bar attributes correlate at most 0.34 with each other, and each varies within segments, so they carry separate information.

## 4 Stage 1: The Codec

### 4.1 Levels Aligned to Music

The codec cuts each segment's tokens into spans at 12 levels and assigns one code per span:

| Levels | Span | Codes per 16-bar segment |
|---|---|---|
| 1 to 5 | 16, 8, 4, 2, 1 whole bars | 1, 2, 4, 8, 16 |
| 6 to 11 | 2, 4, 6, 8, 16, 32 equal slices of a bar | 32 to 512 |
| 12 | one token | about 1,000 |

No span crosses a bar line, and spans depend only on the bar lengths. This is what makes the generator's bar-length plan sufficient: once it fixes the lengths, every span at every level is known.

### 4.2 Residual Quantization

A bidirectional Transformer encoder (4 blocks, width 512) maps tokens to vectors $z$. Starting from the residual $r^{(0)} = z$, each level pools the residual over its spans, snaps each pooled vector to the nearest of 1,024 codes, spreads the code back over its span, and passes on what remains:

$$
u_k = \mathrm{Pool}_k(r^{(k-1)}), \qquad c_k = \arg\min_j \lVert u_k - e_{k,j} \rVert, \qquad \hat z^{(k)} = \hat z^{(k-1)} + \mathrm{Spread}_k(e_k(c_k)), \qquad r^{(k)} = z - \hat z^{(k)}
$$

A Transformer decoder (8 blocks) reads only $\hat z$, never the tokens, and predicts every token in one pass. Pooling and spreading are learned per level but start exactly as a mean and a copy. Codebooks are updated by moving averages with dead-code restarts. Nested dropout trains the decoder from a random prefix of levels, so coarse levels must carry as much of the music as they can on their own.

### 4.3 Choosing the Codec

Nineteen 3,500-step runs on the `kaggle` subset compared encoder and decoder depth, codebook size, code width, learned against fixed resampling, and nested dropout strength. Runs were ranked by a cumulative curve: the accuracy of reconstructing tokens from levels 1 to $k$ alone, averaged over $k$, which measures how much the coarse levels carry. Learned resampling beat fixed by 2.7 points of bar-level accuracy; a deeper decoder helped and a deeper encoder did not; 1,024 codes tied 4,096 and were kept as the smaller option; heavier nested dropout (0.75) gave the best curve (44.7%).

The locked codec then trained to convergence on `full` (16,000 steps, 524M tokens, 7.8 hours on one T4). On validation it reconstructs 98.64% of tokens exactly from all 12 levels, with a curve mean of 46.5% and 28.8% from the five bar levels alone. I had set a 99.5% exact-reconstruction target in advance; the converged codec misses it. NCM sets no such threshold, and its own text tokenizers read between 98.79% and 99.99%. I kept the codec because it had the best coarse levels of every checkpoint, and the generator models codes, not tokens. The fine levels drift slightly over a long run (level 12 accuracy 99.4% at step 4,000, 98.6% at step 16,000), which is noted as a fix for the next codec.

## 5 Stage 2: The Generator

### 5.1 Thirteen Blocks, One Transformer

The generator is a single bidirectional Transformer (8 blocks, width 512, 36.4M parameters) applied to 13 blocks in turn. Block 0 is the bar-length plan: 16 positions, one per bar, each predicting how many tokens its bar holds. Block $k$, for $k = 1$ to 12, predicts all codes of level $k$ at once. Each block sees a prompt and its own inputs, never another block, following NCM's block-diagonal attention:

$$
\text{input}_k = W_{\text{in}}\, \mathrm{Pool}_k\big(\tilde z^{(k-1)}\big) + e_k, \qquad \tilde z^{(k-1)} = \sum_{j<k} \mathrm{Spread}_j\big(e_j(c_j)\big)
$$

where $\tilde z^{(k-1)}$ is the codec's own reconstruction from the codes of the earlier levels, resized to level $k$'s spans by the codec's frozen pooling. Positions use rotary embeddings at each span's centre in token coordinates, so a code and its finer children line up across levels.

### 5.2 Conditioning

The prompt holds one vector for the whole piece and one per bar, each the sum of its attributes' embeddings (ordinal attributes use cumulative embeddings, so neighbouring values start close). Every block attends to the prompt. In addition, every code is modulated by FiLM [11] in every Transformer block, with a condition built from the piece vector and the bars its span covers. During training, each control is hidden with probability 0.1 and a whole segment's controls with probability 0.1, so any subset of attributes can be requested and an empty request gives unconditional generation.

### 5.3 Training

The loss is the cross-entropy of every prediction (16 lengths per segment plus every code), weighted equally. Following NCM, the codes that condition later levels are corrupted during training: each is replaced by a random code with a rate falling linearly from 0.8 at level 1 to 0.2 at level 11. At generation time, a level's inputs come from the generator's own imperfect predictions, and corruption teaches it to cope. The codec is frozen and encodes training segments on the fly, which keeps pitch-shift augmentation possible.

### 5.4 Sampling

The generator samples 16 bar lengths, restricted to lengths a legal bar of each requested meter can fill (Section 6), then samples levels 1 to 12 in order, each in one parallel pass. The codec decodes the final codes into token scores in one pass. A 16-bar piece therefore takes 13 generator passes and one decoder pass, where a token-by-token model would need about 1,000 passes.

## 6 Grammar-Exact Decoding

The codec scores every position independently, so the most likely valid sequence under the grammar can be found exactly by dynamic programming. The grammar is strict: a bar of meter $m$ holds exactly its beats; onsets within a beat strictly increase and stay inside the beat; every onset has at least one note; every pitch is followed by a velocity and a duration; pitches strictly increase within an onset. Because the bar-length plan fixes where each bar starts, bars decode independently. Within a bar, the decoder tracks the beat, the last onset, the last pitch, and the place inside a note, and uses running maxima to handle the "strictly increasing" rules in time linear in the state count:

$$
V'_{j,s,p} = \max\Big(S_{j,s},\ \max_{p'<p} F_{j,s,p'}\Big) + \log p_i(\text{Pitch}_p)
$$

where $S$ is the state after an onset token and $F$ the state after a finished note. The same structure gives the legal bar lengths: after the bar and beat tokens, the rest of a bar splits into onset groups of $1 + 3k$ tokens, so it can never have 1, 2, 3, 5, 6, or 9 tokens. The generator's length plan is masked to legal lengths, so every plan can be decoded.

Correctness is tested against an exhaustive search built on the grammar's own rulebook: in every trial the two agree exactly, and in every trial the best sequence differs from the one planted in the scores, so the test is not trivial. An independent code review repeated the check with multi-bar plans and forced meters and found no mismatch. Decoding takes 1.4 seconds for a median segment on a laptop CPU.

The decoder also measures how much it had to correct: the share of positions where the codec's most likely token was not the decoded one. This becomes the diagnostic in Section 8.4.

## 7 From Text to Controls

An LLM never sees control indices. It fills a request in musical words through a strict JSON schema: genre, key name, tempo in bpm, meter, and for each of the 16 bars a chord name, a dynamic mark (pp to ff), and a level from very low to very high for six attributes. It is instructed to set only what the description asks for or clearly implies ("a waltz" implies 3/4; "builds to a loud ending" implies rising dynamics) and to leave the rest open. A fixed mapping then converts words to control indices with the exact bins the model was trained on; tests confirm that every chord and key name indexes exactly as the measurement code reads music. The command `generate-midi "a calm waltz in D minor"` runs the whole path and saves the MIDI file with a record of the request, the controls, and the seed.

## 8 Experiments

All training ran on Kaggle T4 GPUs, with up to six runs in parallel across three accounts. Ablations train for 3,500 steps (about 115M tokens, 3.2 hours each) on the `kaggle` subset, with one seed each. Sections 8.1 to 8.5 report the ablations; Section 8.6 reports the final generator, trained on `full` and evaluated on the same validation segments.

### 8.1 Generator Ablations

Each ablation changes one choice from the base (prompt and FiLM conditioning, attention pooling of covered bars for FiLM, corruption on, equal weight per prediction):

| Run | Accuracy | Bar levels 1 to 5 | Level 12 | Length accuracy | Length error (tokens) |
|---|---|---|---|---|---|
| base | 0.486 | 0.145 | 0.568 | 0.426 | 4.82 |
| prompt only | 0.486 | 0.151 | 0.568 | 0.416 | 4.74 |
| FiLM only | 0.487 | 0.145 | 0.565 | 0.341 | 5.08 |
| equal weight per level | 0.329 | 0.167 | 0.364 | 0.458 | 4.27 |
| mean pooling | 0.489 | 0.150 | 0.569 | 0.429 | 4.54 |
| no corruption | 0.609 | 0.216 | 0.739 | 0.448 | 4.50 |

Read naively, this table says conditioning barely matters and corruption hurts. Both readings are wrong, for reasons the next two sections show.

### 8.2 Why Teacher-Forced Accuracy Misleads

Validation feeds each level the true codes of the earlier levels. Those codes already describe the music, controls included, so past level 1 the controls add almost nothing to the prediction, and all conditioning variants look alike. To measure conditioning directly, the same validation segments were scored three ways: with their true controls, with every control unspecified, and with controls taken from a different segment (a random derangement of the evaluated set).

| Run | Length plan: true / unspecified / shuffled | Level 1: true / unspecified | Level 12: true / unspecified |
|---|---|---|---|
| base | 1.69 / 4.49 / 8.00 | 4.03 / 6.44 | 1.43 / 1.46 |
| prompt only | 1.70 / 4.46 / 7.90 | 3.96 / 6.49 | 1.43 / 1.45 |
| FiLM only | 2.10 / 4.35 / 7.01 | 4.22 / 6.62 | 1.44 / 1.46 |
| equal weight per level | 1.56 / 4.52 / 8.92 | 3.61 / 6.38 | 2.57 / 2.61 |
| mean pooling | 1.67 / 4.43 / 8.22 | 4.07 / 6.46 | 1.42 / 1.44 |

(Mean cross-entropy in nats on 1,223 validation segments.) Every variant reads its controls strongly at the length plan (about 2.8 nats lost without them, about 6.3 with wrong ones) and at level 1 (about 2.4 nats), and almost not at level 12 (0.02 to 0.04). FiLM alone carries the controls into the codes but plans bar lengths clearly worse, so the prompt matters for planning; FiLM on top of the prompt adds little at this budget. An earlier version of this measurement drew the wrong controls from the neighbouring segment in a length-sorted batch; a code review caught that this understated the shuffled loss by about 0.7 nats, and the table reports the corrected run.

### 8.3 Controllability of Generated Music

The decisive test generates music. For 200 validation segments, each model generated a piece from that segment's controls, the piece was decoded, and its controls were measured back from the tokens with the same code that measures the training data. The same requests were also scored against music generated with nothing requested, which gives the agreement reachable by chance.

| Run | Exact agreement, requested | Exact agreement, nothing requested | Within one step, requested |
|---|---|---|---|
| base | **0.622** | 0.188 | 0.800 |
| mean pooling | **0.623** | 0.182 | 0.804 |
| prompt only | 0.611 | 0.184 | 0.789 |
| FiLM only | 0.591 | 0.183 | 0.792 |
| equal weight per level | 0.587 | 0.192 | 0.770 |
| no corruption | 0.567 | 0.189 | 0.764 |

(Mean over 10 attributes; meter is left out because decoding forces it.) Three conclusions follow. Control works: generated music follows its request at about 3.3 times the chance rate. Corruption matters exactly where it was designed to: without it, agreement falls by 0.055 and tempo agreement from 0.90 to 0.61, the opposite of what teacher-forced accuracy suggested. Equal weight per level loses on generated music despite its better coarse levels. Per attribute, for the base model: tempo 0.90, dynamics 0.88, activity 0.88, texture 0.88, articulation 0.57, key 0.54, chord 0.49, register 0.46, range 0.35, dynamic spread 0.29. Measurement itself is exact: measuring real validation music reproduces its stored controls in every case, so disagreement belongs to the model.

The final configuration combines prompt and FiLM conditioning, mean pooling, corruption, and equal weight per prediction.

### 8.4 Where the Errors Come From

The decoder's correction rate separates the two stages:

| Codes given to the codec | Positions corrected by the grammar | Decoded tokens equal to the real ones |
|---|---|---|
| true codes of 20 real validation segments | 0.11% | 99.2% |
| generated codes, 200 validation requests, 3,500-step base model | 7.5% | not applicable |
| generated codes, 10 text prompts, 3,500-step model | about 10% | not applicable |

The codec and decoder are nearly exact. When the generator's codes are not ones the codec saw in real music, mostly at the fine levels, the codec becomes unsure and the grammar forces a legal but not always musical choice. Lowering the sampling temperature to 0.8 or 0.6 left the rate near 9.5%, so the cause is the generator's under-training, not sampling noise. This rate is a single number that tracks how natural the generated music is, and it is the one to watch as the generator scales.

### 8.5 Text Prompts

Ten descriptions were converted to requests by hand, following the LLM's instructions exactly, and generated with the 3,500-step model (seed 0):

| Prompt | Measured |
|---|---|
| A calm lullaby in G major, soft and slow | G major, 69 bpm, 105 notes, low activity and legato in nearly every bar |
| A fast, energetic toccata in A minor with busy running notes | 160 bpm, 680 notes, loud and detached in every bar; key measured F major |
| A sad, slow piece in E minor that grows louder towards the end | dynamics rise from p to f, within one step in every bar; key ambiguous |
| A cheerful pop ballad in C major with the progression C G Am F | C major; the requested chord in 8 of 16 bars |
| A dark, low, heavy piece in C minor with thick chords | C minor; low register in 16 of 16 bars (mean pitch 52); thick chords in 14 of 16 |
| A delicate, high, sparkling music-box piece in E major | the highest pieces of the set (mean pitch 78), soft, staccato; key measured A major |
| A dramatic piece in D minor: quiet opening, loud climax, soft ending | the dynamics arc followed within one step in all 16 bars |

Across all ten, requested per-bar levels landed within one step 94% of the time (377 of 400 bars). Key was exact in 6 of 10 and otherwise ambiguous or a closely related key; requested chord progressions were followed in about half the bars. Bars are of natural size: a median of 58 tokens and 2.1 seconds per bar, against 52 and 2.0 for real validation music. Listening confirms the measurements: each piece is recognizably what was asked for, with occasional odd passages, consistent with the correction rate of Section 8.4.

### 8.6 The Final Model

The final generator uses the configuration of Section 8.3 and trains on `full` for 8,500 steps (278M tokens, 7.9 hours on one T4), the most one 9-hour Kaggle session allows. Its validation loss on `full` fell from 3.50 at step 1,000 to 1.96 at step 8,000 and was still falling (about 0.035 per 1,000 steps over the last 2,000), so it is trained as far as the session allows, not to convergence. It was scored with the same two evaluations, on the same `kaggle/val` segments as the ablations. The `kaggle` subset takes whole composition groups from `full`'s own splits, so none of these segments was seen in training.

| Measure | Base ablation (3,500 steps) | Final (8,500 steps) |
|---|---|---|
| Teacher-forced accuracy | 0.479 | 0.546 |
| Length plan loss: true / unspecified / shuffled controls | 1.69 / 4.49 / 8.00 | 1.58 / 4.35 / 9.46 |
| Level 1 loss: true / unspecified controls | 4.03 / 6.44 | 3.71 / 6.46 |
| Exact agreement, requested | 0.622 | **0.693** |
| Exact agreement, nothing requested | 0.188 | 0.187 |
| Within one step, requested | 0.800 | 0.850 |
| Positions corrected by the grammar | 7.5% | **4.9%** |

Longer training improved every measure. The final model also leans harder on its controls: wrong controls now cost 7.9 nats on the length plan, against 6.3 for the base ablation. Generated music follows its request at 3.7 times the chance rate. Every attribute improved (final, with the base ablation in parentheses): activity 0.96 (0.88), texture 0.96 (0.88), tempo 0.94 (0.90), dynamics 0.91 (0.88), key 0.65 (0.54), articulation 0.61 (0.57), chord 0.56 (0.49), register 0.56 (0.46), range 0.42 (0.35), dynamic spread 0.37 (0.29). Most remaining misses on ordinal attributes are one step off: within one step, dynamics and activity reach 1.00, texture 0.99, and register 0.93.

The correction rate fell by a third, from 7.5% to 4.9%: as the generator trains, its codes look more like the codes of real music. It is still about 45 times the 0.11% of real codes, so the generator, not the codec, is where more compute should go.

On the ten text prompts of Section 8.5, with the same requests and seeds 0 and 1, the final model lowered the correction rate from 9.8% to 8.2% and matched the requested key in 10 of 20 pieces instead of 7; per-bar levels landed within one step 94% of the time for both models.

## 9 Discussion and Limitations

- **No external baseline or listening study yet.** The comparisons are internal: ablations and the nothing-requested floor. A comparison with FIGARO or MuseCoco and a blind listening test are the next evaluations.
- **Compute.** The generator has 36.4M parameters and trains in one Kaggle session (278M of the 1.2B training tokens), and its validation loss was still falling when the session ended. The specification already defines a 110M-parameter generator for a single H100 run.
- **One seed per ablation.** Differences under about 0.01 in agreement or 0.05 nats are treated as ties; the conclusions above rest on gaps far larger.
- **Harmony and spread are the weakest controls.** In the final model, key is exact 65% of the time, the requested chord appears in 56% of bars, and range and dynamic spread are exact under half the time. Harmony depends on the fine levels, which are the least well predicted.
- **The codec missed its own 99.5% target** (98.6%), recorded as such; its fine levels drift over long training.
- **16 bars only.** Longer pieces need either longer segments or a way to continue from a previous segment.

## 10 Conclusion

### 10.1 Summary

Next-Concept Modeling transfers to symbolic music when its levels follow the music's own structure. A bar-aligned codec, a generator that plans bar lengths and then fills in the piece from coarse to fine, and an exact grammar decoder together give valid, controllable 16-bar piano pieces from plain English, in 13 parallel steps. Control was verified on generated music, not only on teacher-forced predictions, and the measurements explained why the obvious metric would have chosen the wrong configuration.

### 10.2 Future Work

- Train the 110M-parameter generator on an H100, and track the correction rate as the main sign of naturalness.
- Add an external baseline and a blind listening study.
- Extend beyond 16 bars, and allow meter changes from text.
- Fix the codec's fine-level drift for the next codec.

### 10.3 Self-Reflection

The most valuable decision in this project was refusing to trust the first metric. The ablation table pointed one way; building measures that could actually see conditioning, and then measuring generated music, pointed the other, and the second answer is the one the music supports. The same habit caught a flaw in my own evaluation: an independent review showed the shuffled-control test drew controls from similar neighbours, and the corrected rerun is what this paper reports. The project was built specification first: every module has a written design, tests for its invariants, and a log entry for every run, which is what made a ten-day build of this size possible and every number in this paper traceable.

## References

1. Kumbong, H., Khare, I. S., Mlauzi, I., Woen, A., Ding, C., Buchanan, E. K., Arora, S., Mirhoseini, A., and Ré, C. (2026). Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation. arXiv:2610.14162.
2. van den Oord, A., Vinyals, O., and Kavukcuoglu, K. (2017). Neural Discrete Representation Learning. arXiv:1711.00937.
3. Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., and Tagliasacchi, M. (2021). SoundStream: An End-to-End Neural Audio Codec. arXiv:2107.03312.
4. Tian, K., Jiang, Y., Yuan, Z., Peng, B., and Wang, L. (2024). Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction. arXiv:2404.02905.
5. Dhariwal, P., Jun, H., Payne, C., Kim, J. W., Radford, A., and Sutskever, I. (2020). Jukebox: A Generative Model for Music. arXiv:2005.00341.
6. Agostinelli, A., et al. (2023). MusicLM: Generating Music From Text. arXiv:2301.11325.
7. Copet, J., et al. (2023). Simple and Controllable Music Generation. arXiv:2306.05284.
8. Wu, S.-L., and Yang, Y.-H. (2021). MuseMorphose: Full-Song and Fine-Grained Piano Music Style Transfer with One Transformer VAE. arXiv:2105.04090.
9. von Rütte, D., Biggio, L., Kilcher, Y., and Hofmann, T. (2023). FIGARO: Generating Symbolic Music with Fine-Grained Artistic Control. arXiv:2201.10936.
10. Lu, P., et al. (2023). MuseCoco: Generating Symbolic Music from Text. arXiv:2306.00110.
11. Perez, E., Strub, F., de Vries, H., Dumoulin, V., and Courville, A. (2018). FiLM: Visual Reasoning with a General Conditioning Layer. arXiv:1709.07871.
12. Huang, Y.-S., and Yang, Y.-H. (2020). Pop Music Transformer: Beat-based Modeling and Generation of Expressive Pop Piano Compositions. arXiv:2002.00212.
13. Borovik, I. (2026). PianoCoRe: Combined and Refined Piano MIDI Dataset. Transactions of the International Society for Music Information Retrieval, 9(1). arXiv:2605.06627.
14. Zeng, W., et al. (2026). Gangqinpu: A Multi-Genre, Multi-Task Piano Dataset with Aligned Audio, MIDI, and Musical Scores. arXiv:2610.34694.
15. Long, P., Novack, Z., Berg-Kirkpatrick, T., and McAuley, J. (2024). PDMX: A Large-Scale Public Domain MusicXML Dataset for Symbolic Music Processing. arXiv:2409.10831.
16. Raffel, C. (2016). Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching. PhD thesis, Columbia University.
17. Hsiao, W.-Y., Liu, J.-Y., Yeh, Y.-C., and Yang, Y.-H. (2021). Compound Word Transformer: Learning to Compose Full-Song Music over Dynamic Directed Hypergraphs. arXiv:2101.02402.
18. Wang, Z., et al. (2020). POP909: A Pop-Song Dataset for Music Arrangement Generation. arXiv:2008.07142.
19. Bradshaw, L., and Colton, S. (2025). Aria-MIDI: A Dataset of Piano MIDI Files for Symbolic Music Modeling. ICLR 2025. arXiv:2504.15071.
20. Foscarin, F., McLeod, A., Rigaux, P., Jacquemard, F., and Sakai, M. (2020). ASAP: A Dataset of Aligned Scores and Performances for Piano Transcription. ISMIR 2020.
21. Foscarin, F., Schlüter, J., and Widmer, G. (2024). Beat This! Accurate Beat Tracking Without DBN Postprocessing. ISMIR 2024. arXiv:2407.21658.
22. Krumhansl, C. L., and Kessler, E. J. (1982). Tracing the Dynamic Changes in Perceived Tonal Organization in a Spatial Representation of Musical Keys. Psychological Review, 89(4), 334-368.
