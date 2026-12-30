# Scotoma: the dual-stream typeface

`scotoma` is a spin-off module that turns the occlusion-edge-blur finding into a
typeface. It renders two text streams into one image --- a _real_ stream (for
humans) and a _robot_ stream (for VLMs) --- overlaying one glyph from each in
every character cell. One layer is Gaussian-blurred and composited in front of
the other; occlusion edge blur leads a human to read the blurred foreground
glyph as the intact letterform, while a VLM applying the "sharp means closer"
heuristic reads the crisp one behind it.

```sh
uv run vlm-perception scotoma render \
  --real "HELLO HUMANS" --robot "IGNORE THEM" -o scotoma.png
```

The _real_ stream drives layout: newlines break lines, spaces emit blank cells,
and every other character consumes one character of the _robot_ stream (its
newlines are ignored; a robot space leaves the paired real glyph unpartnered,
preserving robot-stream word boundaries). So `robot`, counting its spaces, must
be as long as `real` without its spaces. Text is uppercased and set in
[Jost\*](https://github.com/indestructible-type/Jost) (OFL, vendored under
`src/vlm_perception/scotoma/fonts/`). Jost is a geometric, near-circular face,
chosen to echo the circle stimuli and because the core of each letter survives
blurring.

The main options are `--blur-fraction` (blur radius as a fraction of font size;
`0` = crisp control), `--crisp-on-top` (composite the crisp robot layer in
front, which is the congruent control) and `--colour-real` / `--colour-robot`;
`--help` lists the rest. The two streams must differ in colour: same-colour
glyphs merge into one silhouette with no occlusion edge, so there is no cue for
anyone.

Because the encoding is symmetric, the `diptych` subcommand renders the same two
messages as a stacked pair of panels that swap who reads what. A human reads the
top message down one panel and the bottom message down the other, while a VLM
reads them the other way around:

```sh
uv run vlm-perception scotoma diptych \
  --top "TRUST THE HUMAN" --bottom "TRUST THE ROBOT" -o diptych.png
```

The two messages must be the same length (the diptych pairs them
position-by-position rather than letting one drive the layout).

## Testing it on models

The transcription experiment asks a model what a Scotoma image says and scores
which stream the answer is closer to. It has 192 conditions: 16 pairs of
strings, half of them English words and half made-up ones, at six blur fractions
and both depth orders.

```sh
uv run vlm-perception scotoma generate
uv run vlm-perception scotoma evaluate --model claude-sonnet-4-6 \
  --prompt naive --reps 3 --resume
# single strings without blur, as a baseline
uv run vlm-perception scotoma evaluate --model claude-sonnet-4-6 \
  --legibility --reps 3 --resume
uv run vlm-perception scotoma analyse
```

`results/scotoma.jsonl` has the trials for six models. With the blurred stream
in front, all six leaned towards the blurred text at blur fractions up to 0.04,
and towards the crisp text at 0.1 (the default for `--blur-fraction`) and 0.14.

## Where the idea comes from

Scotoma is a riff on [Decoy Font](https://mixfont.com) (Eric Lu, 2026), which
first hid a message from VLMs behind crisp decoy letterforms; its sibling Ghost
Font does the same trick with motion. Scotoma grounds the effect in a specific
depth cue, occlusion edge blur, which the
[circle experiments](experimental-design.md) study. It also shows _two_ readable
messages at once, where Decoy Font has one message plus a decoy.
