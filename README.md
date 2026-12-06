# bayes-eval

Interactive, self-contained HTML pages on how to assess error in a Bayesian model.

- **`index.html`**: the guide. Break models on purpose and see which metrics notice:
  point errors, calibration (coverage, PIT), proper scores (log score, CRPS,
  interval score) and ELPD comparison.
- **`compute.html`**: how each Part 1 value is calculated, with formulas, worked
  arithmetic and copy-paste NumPy, SciPy and PyMC code. Sliders update the code's
  inputs and expected outputs.

Both pages run entirely in the browser, with no build step and no external libraries.

## Usage

```sh
make run       # open both pages
make install   # uv sync: numpy, scipy, pymc, pytest
make test      # run every snippet on compute.html and check its output
```

The tests extract each Python snippet from `compute.html` and check what it prints
against SciPy. They also render the page in headless Chrome (skipped if Chrome isn't
installed) to confirm the values shown in the comments match the code's real output.
