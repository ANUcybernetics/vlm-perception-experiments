# vlm-perception

Do vision-language models (VLMs) assume that crisp objects are in front of
blurred objects?

This project generates simple stimuli --- pairs of overlapping circles where one
is crisp and one is Gaussian-blurred --- and asks VLMs to determine which circle
occludes the other. The hypothesis is that current VLMs struggle when the
blurred circle is in front, because they have a prior that crisp means
foreground.

## Setup

Requires [mise](https://mise.jdx.dev/) (which provides `uv`):

```sh
mise install
uv sync
```

Set API keys for the providers you want to test:

```sh
export ANTHROPIC_API_KEY="..."
export OPENAI_API_KEY="..."
```

## Usage

### Generate stimuli

```sh
uv run vlm-perception generate                # full factorial
uv run vlm-perception generate --blur-sweep   # blur sweep
```

The full factorial crosses depth order, spatial position and colour pairs. The
blur sweep varies the blur radius, and its 0px level (no blur) is a baseline
where models have no blur cue. The
[experimental design](docs/experimental-design.md) lists every condition.

### Run evaluation

```sh
uv run vlm-perception evaluate --model claude-sonnet-4-6 --reps 3
uv run vlm-perception evaluate --model gpt-5.4-mini --reps 3 --prompt minimal
uv run vlm-perception evaluate --model claude-sonnet-4-6 --reps 3 --prompt thinking
```

The [prompt variants](docs/experimental-design.md#prompt-variants) run from a
bare question to chain-of-thought and provider-level reasoning.

Multiple models and prompts can be specified in a single run, and they execute
concurrently via asyncio with per-provider rate limiting:

```sh
uv run vlm-perception evaluate \
  --model claude-sonnet-4-6 --model gpt-5.4-mini \
  --prompt neutral --prompt cot \
  --reps 3
```

Use `--blur-sweep` to evaluate the reduced blur radius sweep conditions instead
of the full factorial:

```sh
uv run vlm-perception evaluate --model claude-sonnet-4-6 --reps 3 --blur-sweep
```

`uv run vlm-perception evaluate --help` lists the available models, prompts and
options. Use `--limit N` to evaluate only the first N conditions, and `--resume`
to skip trials already present in the results file, which is useful for
recovering from partial runs or errors.

Results are appended to `results/results.jsonl`.

### Plot figures

```sh
uv run vlm-perception plot --results-path results/results.jsonl
```

Generates stimulus-response and prompt invariance charts as PDF.

### Analyse results

```sh
uv run vlm-perception analyse
```

Prints a full statistical report: depth order effect (Fisher exact, odds
ratios), blur stimulus-response (Cochran-Armitage trend), zero-blur baseline
(binomial test), model and prompt effects (chi-square with Holm-corrected
pairwise comparisons), and a summary table.

An automated judge can also
[label the reasoning traces](docs/experimental-design.md#judging-reasoning-traces)
for use of the "sharp = closer" heuristic.

## Scotoma typeface

`scotoma` is a spin-off module that turns the finding about occlusion edge blur
into [a typeface that humans and VLMs read differently](docs/scotoma.md).

## Documentation

- [experimental design](docs/experimental-design.md): stimuli, conditions,
  prompts and the reasoning-trace judge
- [Scotoma](docs/scotoma.md): the typeface, its transcription experiment and
  where the idea comes from

## Licence

MIT (see [LICENSE](LICENSE)). The vendored Jost\* font is licensed separately
under the SIL Open Font License (see
`src/vlm_perception/scotoma/fonts/OFL.txt`).

Copyright (c) 2026 Ben Swift, Jess Herrington
