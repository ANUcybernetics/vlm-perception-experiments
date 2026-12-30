# Experimental design

## Stimulus parameters

- canvas: 512x512px, background RGB (128, 128, 128)
- circle radius: 100px, centre offset: 75px (~25% area overlap)
- colours: 6 OKLCH hues at L=0.7, C=0.15 (red, yellow, green, cyan, blue,
  magenta)

## Full factorial (120 conditions)

The original design fully crosses depth order, spatial position, and colour
pairs at a fixed blur radius of 20px:

- **depth order** (2): crisp on top, blurred on top
- **spatial position** (2): crisp circle on left, crisp circle on right
- **colour pairs** (30): 6 x 5 hue combinations, excluding same-colour

## Blur radius sweep (96 conditions)

A preliminary full-factorial study showed no significant effects of colour pair
or spatial position. The blur sweep therefore uses a reduced design to
efficiently test the effect of blur strength:

- **blur radius** (6): 0, 4, 8, 12, 16, 20px
- **depth order** (2): crisp on top, blurred on top
- **spatial position** (2): crisp circle on left, crisp circle on right
- **colour pairs** (4): red/cyan, yellow/blue, green/magenta, cyan/red
  (complementary pairs spanning the hue wheel)

## Dependent variable

Binary left/right response parsed from VLM output. When using the `thinking`
prompt variant, reasoning traces (Anthropic extended thinking) are also
captured.

## Prompt variants

- **neutral** (default) --- describes the image and asks which circle is in
  front
- **minimal** --- bare question with no framing
- **foreground** --- uses explicit foreground/background terminology
- **psychophysics** --- experimental framing mentioning sharpness and blur
- **cot** --- chain-of-thought: asks the model to reason step by step about edge
  continuity in the overlap region before answering. The MAD'26 paper labels
  this "Scripted CoT" to distinguish prescribed-step prompting from the
  free-form reasoning that the `thinking` variant enables.
- **thinking** --- same text as `neutral` but enables provider-level reasoning
  tokens (Anthropic extended thinking / OpenAI `reasoning_effort="medium"`)

Prompt definitions are in `src/vlm_perception/prompts.json`.

## Judging reasoning traces

```sh
uv run vlm-perception judge --concurrency 12
```

Uses Claude Sonnet 4.6 as an automated judge to label each reasoning trace (from
`cot` and `thinking` prompts) on bias-incongruent trials along seven boolean
dimensions related to the verbal heuristic ("sharp = closer") hypothesis. See
`src/vlm_perception/judge.py` for the rubric and the self-judgment-bias caveat.
Judgments append to `results/judgments.jsonl`.

By default only bias-incongruent trials are judged (where the heuristic drives
errors). Use `--include-bias-congruent` to judge both conditions, `--limit N` to
test on a subset first.

Aggregate the labels into per-model frequency tables:

```sh
uv run vlm-perception analyse-judgments
```

Outputs separate breakdowns for the `cot` and `thinking` prompts.
