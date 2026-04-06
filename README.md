# A2: N-gram Language Modeling (MLE and Linear Interpolation Smoothing)

This project implements unigram, bigram, and trigram language models for the A2 assignment.  
Two main components are included:

1. **Unsmoothed Maximum Likelihood Estimation (MLE)** models
2. **Linear interpolation smoothing** over unigram, bigram, and trigram probabilities

All experiments reproduce the perplexity results required by the assignment, including MLE, interpolation, half-data evaluation, and `<UNK>` threshold analysis.

---

## Directory Structure

# A2: N-gram Language Modeling (MLE and Linear Interpolation Smoothing)

This project implements unigram, bigram, and trigram language models for the A2 assignment.  
Two main components are included:

1. **Unsmoothed Maximum Likelihood Estimation (MLE)** models
2. **Linear interpolation smoothing** over unigram, bigram, and trigram probabilities

All experiments reproduce the perplexity results required by the assignment, including MLE, interpolation, half-data evaluation, and `<UNK>` threshold analysis.

---

## Directory Structure

A2/
├── A2-Data/
│ ├── 1b_benchmark.train.tokens
│ ├── 1b_benchmark.dev.tokens
│ └── 1b_benchmark.test.tokens
└── src/
├── mle.py
└── smoothing.py

The file names above are used **exactly as written** inside the Python scripts.  
If you rename or move any dataset files, you must manually update the paths inside the code.

---

## Dataset Requirements

The project expects the following files inside `A2-Data/`:

- `1b_benchmark.train.tokens`
- `1b_benchmark.dev.tokens`
- `1b_benchmark.test.tokens`

Each file contains one sentence per line, tokenized with whitespace.

---

## How the Code Works

Both `mle.py` and `smoothing.py`:

- Read the training data and insert `<START>` and `<STOP>` tokens
- Build unigram, bigram, and trigram frequency tables
- Apply a `<UNK>` threshold during vocabulary construction
- Convert rare tokens to `<UNK>`
- Compute MLE probabilities
- (in smoothing) compute interpolated probabilities using fixed λ values
- Compute perplexity on train, dev, and test sets

### Important Note

The following values are **hard-coded** in the code:

- **File paths**
- **Interpolation weights λ** tested in smoothing
- **UNK threshold (`min_count`)**
- **Number of λ combinations evaluated**

If you want to change these, you must edit the Python files directly.

---

## Running the Unsmoothed MLE Models (Experiment 1)

From the project root:

```bash
python3 src/mle.py
python3 src/smoothing.py

```
