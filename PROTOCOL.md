# Does a clean acceptance threshold transfer to shifted handwriting?

Exploratory benchmark design, 28 December 2026. This document records the
choices before computing the benchmark. It is a local design record, not an
external preregistration. The UCI digits dataset has been used in earlier
coursework. This analysis uses its original bitmap files and a new protocol.

## Question and main comparison

What fraction of the same digits does a classifier still answer, and how
often are its answers wrong, when the input moves two source pixels to the
right? Compare a nearest-neighbour classifier trained on clean digits with
the same procedure trained on three views per digit (original, left two,
right two). Each gets its own threshold for at least 90% coverage on clean
validation inputs. Freeze both thresholds for every test view.

## Design

- Use the four original 32 x 32 bitmap files in the [UCI archive](https://doi.org/10.24432/C50P49).
  Fit with `tra` (1,934), set thresholds using `cv` (946), report `windep`
  (1,797 other-writer cases) as the main test set and `wdep` (943 same-writer
  cases) as a secondary comparison. Do not mix test images into fitting.
- Translate horizontally with zero fill, then sum each 4 x 4 block to form
  64 features. Use squared Euclidean distance to the nearest example of each
  class. Break class ties by the lower digit. Confidence is the gap between
  the two smallest class distances divided by their sum. A zero sum scores
  zero. Accept ties at the cutoff. This score is not a probability.
- For each test panel, report coverage (accepted / total), selective error
  (wrong among accepted / accepted) and forced error (all wrong / total).
  Treat an empty accepted set as undefined for selective error. Count the
  matched transitions between correct answer, wrong answer and abstention
  from clean to shifted. Keep the original digit label on every transformed view.
- Report offsets from -4 through +4, including zero, and target validation
  coverages of 70, 80, 90, 95 and 100 percent. At 100 percent accept every
  case. Use the subset with no ink lost at either four-pixel extreme as a
  common clipping control across offsets. Record how many are eligible.
  This subset may select narrower digits.
- Report all cells, including worse results. The primary operating point
  is +2, 90%, all other-writer cases. The augmentation includes that offset.
  The other offsets diagnose transfer. The comparison uses the same target
  validation coverage. Realised test coverage can differ.
- Summarise this finite panel descriptively. Multiple shifts of one image
  and multiple examples by one writer are dependent. Writer identifiers
  are absent from the individual records. Do not use an independent-image
  significance test or infer population performance from the counts.

## Context

[Geifman and El-Yaniv (2019)](https://proceedings.mlr.press/v97/geifman19a.html)
study the trade-off between error and coverage in selective prediction.
[Liang, Peng and Sun (2024)](https://arxiv.org/abs/2405.05160) study
selective classification under distribution shifts. This small experiment
uses a distance-based rule to audit the operating point without neural
training. It does not reproduce the models from those papers.
