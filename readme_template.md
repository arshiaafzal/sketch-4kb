# Sketch completion in a few kilobytes

You start a drawing, the program finishes it. Each program is one JavaScript file with a single function: `F(strokes)` takes the strokes drawn so far and returns the rest in drawing order. An empty answer means "finished". The size of the file is the whole size: code, constants and every learned number are inside it, and nothing is loaded from outside.

- **Try it:** https://arshiaafzal.github.io/sketch-4kb/ (or open `index.html`, one file, works offline).
- **How it was asked for:** the prompt rules are in [PROMPT.md](PROMPT.md). Built with Claude Opus 5.6.
- **Main program:** `programs/mix3_4096.js`, 4,066 bytes, completes cats, faces and bicycles without being told which.
- **No neural network** is inside any program. Networks were used only to judge drawings, while searching and for the scores.

![Size against quality](pareto.png)

## Results

Official Sketch-RNN test split, 250 drawings per category, each cut at 25, 50 and 75% of its ink. "Recognised" is the share of finished drawings that a separately trained recogniser puts in the right category; it recognises complete human drawings @HUMAN@ of the time on the three-category set. "Distance" is the average gap to the person's own finished drawing, as a share of its size. The standard error of a recognition number averaged over the three cuts is about 1 point for the mixed sets and up to 2 for single categories.

### Cat, face or bicycle, no label given
@MIX3@

### Ten categories, no label given
@MIX10@

### One category per program
@ONE@

"Next stroke" is the gap between the first new stroke and the person's real next stroke. All numbers, including the feature distance (FD) to human drawings, are in `results.json`.

### What the numbers say

- With three categories, 4 KB matches the 2.3 MB Sketch-RNN trained here on recognition (within the error) and is closer to the person's drawing at every cut. Google's models, told the category, are far better at 25% (83% against 52%).
- With ten categories Sketch-RNN is clearly better on recognition (44 / 69 / 81% against 31 / 50 / 68%).
- **Sketch-RNN predicts the next stroke better everywhere** (0.16 against 0.22 on three categories). These programs finish a drawing plausibly; they do not predict what this person draws next as well.
- 16 KB is barely better than 4 KB. More stored figures stop helping; choosing the right one from little ink is the limit.
- At 75% of the ink, drawing nothing or one straight line gives the smallest distance of all. That metric rewards caution late in a drawing, so read it together with recognition.

## The mathematics

**1. A stroke is a chord plus a vibrating string.** With t from 0 to 1 along the pen path,

    stroke(t) = m + c (t - 1/2) + s1 sin(pi t) + s2 sin(2 pi t) + s3 sin(3 pi t) + s4 sin(4 pi t)

`m` is the middle, `c` the vector from start to end, `s1..s4` the bends. All are pairs of small integers on a grid. Between 93 and 98% of the shape energy sits in the first three harmonics, and in 9 of the 10 categories it falls off roughly as 1/k^3.5 to 1/k^4.6 (bicycle 4.2, cat 4.1; the exception is 2.6), so few numbers are enough.

**2. A drawing is an ordered list of such strokes, up to size and place.** For a stored figure with points `p_i` matched by arc length to the ink `o_i`, the best scale and the score have closed forms:

    scale = cov(p, o) / (var(p) + kappa)        score = cov(p, o)^2 / (var(p) + kappa)

`kappa` stops the program from blowing up a tiny detail to fit the ink. Mirror images are tried too, and the last stroke may be 25, 40, 55, 70, 85 or 100% done. The best score wins, and the program draws the strokes that are still missing, starting exactly at the pen.

**3. The integers are stored as text.** At 1 KB one character holds one harmonic. At 4 and 16 KB an adaptive arithmetic coder packs 12 integers per stroke into about 3.7 characters. The 4 KB program holds 97 figures with 843 strokes; decoder and drawing rule take about 950 bytes.

Those figures are learned constants, and at 4 KB they are most of the file. It is fair to call this a very compressed memory of typical drawings plus a rule for fitting one to your ink. All of it is counted in the size.

## Laws found in the data

| Law | Evidence |
|---|---|
| People repeat themselves | 13 to 37% of later strokes repeat an earlier stroke of the same drawing; 4 to 23% against another person's drawing |
| The pen turns at a limited rate | PySR: next turn = last turn, clamped at about 0.27 rad per step, explains 17% |
| Strokes stay at the same height | PySR: next vertical position = previous one, explains 22% of the error |
| Coarse to fine | PySR: next stroke's height = 0.11 + previous stroke's height / number of strokes so far, explains 12% |
| Sideways position is nearly unpredictable | the best formula explains 3% |

The PySR formulas explain only 3 to 24% of the error on held-out strokes. They are real but too weak to complete a drawing alone, which is why the programs above 256 bytes store figures. Genetic programming on the choosing rule converged three times to the same thing, misfit + 0.0064 scale^2; more complicated rules did not help. The `kappa` above plays the same role: it charges for large scales.

## The small sizes

- **128 bytes.** Genetic programming on formulas (`gp.py`) failed here: it found lines, not drawings. The cat, face, bicycle and three-category programs at this size are **written by hand** from the laws above and picked on validation data. The bicycle copies your own wheel and adds a frame:

      @BIKE@

  The three-category one always draws a smile. The evolved formulas are kept in `programs/evolved_128/`, and the ten-category program is still one of them. It does no better than drawing nothing.
- **256 bytes.** One figure, evolved point by point on an 11 x 11 grid. The face is 14 characters of text. The cat scores 98 / 99 / 96%, which flatters it: it always draws the same crude cat, which the recogniser likes. The three-category program looks scribbly and does worse at 75% of the ink than the 128-byte one. No ten-category program found at this size beat 128 bytes.

## Limits

- The same start always gives the same finish. Sketch-RNN can offer variety.
- Style is kept through size, place, proportions of the best-fitting figure and mirror side, not learned from the person's line.
- The single-category programs know their category because they contain nothing else. The fair comparison for them is Google's Sketch-RNN for that category, listed beside them.
- Scoring above the human rate means "typical", not "better than a person". The search used other recognisers, which share some taste with the final one.
- The label-free Sketch-RNN baselines were trained here, 40 minutes (3 categories) and 60 minutes (10 categories) on one GPU. Longer training could improve them. The per-category ones are Google's released models, with input scale and temperature tuned on validation data.
- Everything was tested on QuickDraw drawings and simulated mouse drawings, not with real people.

![Test drawings, first six per category at 25, 50 and 75%, not picked](pictures/test_gallery.png)

![Clean hand-made beginnings](pictures/clean_starts.png)

## Reproduce

Setup: PyTorch, NumPy and Node 22 (`node/bin/node`, or change `NODE` in `evaluate.py`). Put the Sketch-RNN `.npz` files from the [QuickDraw dataset](https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset) into `data/`, for example `https://storage.googleapis.com/quickdraw_dataset/sketchrnn/cat.npz`. The Google baselines need Magenta's pretrained `.gen.json` models in `srnn_models/`. The recognisers and baselines are not in this repository, so make them first with the commands in the table below.

Scores of the shipped files (needs PyTorch and one GPU; rewrites `results.json`):

    python3 report.py                                  # everything, test split
    python3 report.py mix3_4096                        # one program, merged into results.json
    python3 evaluate.py 3 programs/mix3_4096.js        # validation split
    python3 check.py runs/evo_mix3_4096.pt programs/mix3_4096.js

`check.py` compares the JavaScript with the research code: the decoded integers are identical, and about 87% of completions match stroke for stroke. The rest differ in which figure or finishing point is chosen. All scores come from the JavaScript files.

Search from scratch, in order:

| Step | Command |
|---|---|
| Prefix sets, pictures, recognisers | `evaluate.py make`, `cache.py`, `judge.py <kind> <seed> <gpu>` for `fast`, `fast3`, `fast4`, `search`, `final` |
| Laws | `laws.py`, `sr_data.py`, `sr_laws.py` (in `.venv_sr`), `evolve_rule.py` |
| Candidate tables | `choose.py` |
| 1, 4 and 16 KB | `make_all.py figs cuda:0,cuda:1` (choose, refine, evolve, build; skips files that exist) |
| 128 and 256 bytes | `make_all.py gp cuda:0`, `polyfig.py`, `pick_small.py`, `hand/` |
| Baselines | `train_srnn.py`, `base_mix.py`, `base_srnn.py` |
| Chart and demo | `chart.py` (in `.venv_pw`), `make_demo.py`, `test_demo.py` |

`video/make_video.py` renders the clip (`video/sketch_4kb_purple.mp4`). `readable/mix3_4096_readable.js` is the main program with long names and comments; it gave the same output on all 900 validation inputs tried.

## Credits

- Drawings: [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google, CC BY 4.0. The programs' stored figures are learned from it, and the pictures and video show some of its drawings.
- Baseline: [Sketch-RNN](https://arxiv.org/abs/1704.03477) by David Ha and Douglas Eck.
- Look of the page and video, and the idea of counting every byte: [Miles Cranmer's 154-byte MNIST classifier](https://x.com/MilesCranmer/status/2137236204248764563).
- Fonts: IBM Plex Mono (SIL Open Font License, `assets/IBM-Plex-LICENSE.txt`) and a subset of Latin Modern Math (GUST Font License).
