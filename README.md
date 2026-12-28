# Selective Shift

**After a small shift, 61 digits lost an answer and 65 gained one. Total coverage barely moved.**

[Explore the results](https://marawanmaher.github.io/selective-shift/) · [Protocol](PROTOCOL.md) · [All 360 results](results.csv) · [Citation](CITATION.cff)

A classifier can defer when its confidence is low. If the percentage of inputs it answers stays steady, does it still answer the same inputs? This experiment compares each handwritten digit with a shifted copy. It tracks which digits gain or lose an answer, together with the errors among answers.

## What changed?

The test set contains 1,797 digits from writers outside the training set. Each system's threshold accepts 852 of 946 unshifted validation images, targeting 90% coverage. We keep those thresholds fixed. A shift of +2 means two pixels right on the original 32 × 32 grid, before pooling.

| Training views | Shift | Answered | Coverage | Wrong among answers | Wrong if forced to answer |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 1,509 | 83.97% | 0 / 1,509 | 53 / 1,797 |
| Original | +2 | 1,143 | 63.61% | 12 / 1,143 | 161 / 1,797 |
| Original and ±2 | 0 | 1,493 | 83.08% | 1 / 1,493 | 41 / 1,797 |
| Original and ±2 | +2 | 1,497 | 83.31% | 1 / 1,497 | 48 / 1,797 |

**Where the errors came from.** Without augmentation, 10 of the 12 wrong answers at +2 came from digits the classifier originally deferred. Two came from previously correct answers. All 12 errors remain in the subset of 1,559 digits that lose no ink across any of the nine offsets.

**What the net change hides.** With augmentation, 61 correct answers became deferrals and 65 deferrals became correct answers. One error persisted. Coverage moved by only 0.22 percentage points. The stability of the total conceals 126 changes in which inputs receive an answer.

| Augmented model, original decision ↓ | Correct at +2 | Wrong at +2 | Deferred at +2 |
|---|---:|---:|---:|
| Correct | 1,431 | 0 | 61 |
| Wrong | 0 | 1 | 0 |
| Deferred | 65 | 0 | 239 |

## Reproduce

Use Python 3.11 with NumPy and a `gzip` executable that supports Unix compress files (tested on macOS and Linux). Run from the repository root.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --fetch
```

The last command downloads the public UCI archive on first use, verifies its SHA-256 digest, reconstructs every official test feature and label from the bitmaps, then compares every result with the committed CSV. To work offline after installation, supply a local copy with `python run.py --archive /path/to/digits.zip`. Use `--output rerun.csv` to write a separate table. No credentials, model downloads or GPU are needed.

Serve the interactive report locally with `python -m http.server 8000 --bind 127.0.0.1` and open [localhost](http://127.0.0.1:8000/).

## Reuse the measurement

[selective.py](selective.py) accepts higher-is-better confidence scores from any classifier. Keep both versions in the same case order. Fit the threshold on separate validation scores.

```python
from selective import cutoff, outcomes, paired, summary

limit = cutoff([0.2, 0.5, 0.7, 0.8], 0.75)
truth = [1, 0, 1]
before = outcomes(truth, [1, 0, 0], [0.8, 0.3, 0.6], limit)
after = outcomes(truth, [1, 0, 0], [0.4, 0.7, 0.6], limit)
print(summary(after))  # two answers, one wrong
print(paired(before, after))  # one answer lost and one gained
```

The [runner](run.py) crosses two training sets, two test panels, two subsets, nine offsets and five target coverages. Each row records counts, rates as fractions, the calibration cutoff and a 3 × 3 transition table relative to the same system at zero offset. `windep` holds out writers. `wdep` uses the training writer pool. `intact` excludes inputs that would lose ink at either extreme. The 100% target always answers.

## Limits and provenance

The augmented reference set is three times as large and includes the primary offset. At +4, outside that training range, its coverage falls to 61.10%. The two systems can answer different cases, even at the same validation target. These comparisons describe one nearest-neighbour rule on one dataset. They cannot establish robustness on new tasks or for other classifiers. Several digits share a writer, and the records lack individual writer IDs. All shifts of a digit are paired.

[Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code shifts the original bitmaps, pools pixels and reports derived counts. The source archive stays with UCI. See the [design and related work](PROTOCOL.md).

This independent software experiment grew out of a question from machine vision coursework. It uses a new implementation and public data. An AI assistant designed and implemented this experiment, ran the checks and helped write the report. No claim of peer review is made.

The [MIT licence](LICENSE) covers the software. The original UCI data retain their CC BY 4.0 licence.

[Marawan Maher Youssef](https://marawanmaher.github.io/research/) · [ORCID](https://orcid.org/0009-0003-6830-940X)
