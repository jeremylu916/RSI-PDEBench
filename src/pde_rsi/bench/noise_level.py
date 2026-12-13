"""RSI-PDEbench: whether cases publish their noise level.

Each case's noise_std was noise_fraction times the RMS of the clean solution at the sample points, and noise_fraction
is fixed within a subset (0.5 on Noisy, 0.01 on Hard and Full). A published noise_std therefore gave an exact,
noise-free statistic of the true solution: noise_std / noise_fraction is its RMS at the sample points, which a
solver could invert to pin scale-type coefficients. The noise level is therefore hidden by default.

Runs started with RSI_PDE_HIDE_NOISE_LEVEL=1 (scripts/bench.py run --hide-noise-level) get no noise level in case
views, problem attributes, or task text. bench.py records the setting in bench_entry.json and scores such runs with it.
Runs without it keep the published noise level, so their programs (which may read problem.noise_std) score unchanged.
"""

import os

ENV = "RSI_PDE_HIDE_NOISE_LEVEL"
REDACTIONS = (  # (published text, text without the noise level) in the task texts the agents receive
    ("The noise is\n  Gaussian with standard deviation noise_std (also given).",
     "The noise is\n  Gaussian; its standard deviation is not given."),
    ("Gaussian noise with standard deviation noise_std (one value per component).",
     "Gaussian noise; its standard deviation is not given."),
    ("Gaussian noise with standard deviation noise_std.", "Gaussian noise; its standard deviation is not given."),
    ("compute the data misfit m = sqrt(mean(((u at the data points) - data_u) / noise_std)**2). For the true\n"
     "   equation m is about 1; otherwise it is much larger.",
     "compute the root-mean-square data misfit m = sqrt(mean(((u at the data points) - data_u)**2)). The true\n"
     "   equation leaves only the noise; a wrong class leaves a much larger misfit."),
)


UNSEEN_ENV = "RSI_PDE_UNSEEN_NOTICE"  # Hard-U: set by bench.py run --unseen-notice (off by default)
UNSEEN_NOTICE = ("\n\nHidden test (this subset): it contains case types that never appear among the training and "
                 "validation cases, possibly including equation classes of the library that no training or validation "
                 "case uses, and cases of the types you can see whose coefficients lie outside the range of the "
                 "training and validation cases. Write a program that identifies and solves every class in the "
                 "library with any valid coefficients, not only the cases you can see.\n")


def hidden():
    return os.environ.get(ENV) == "1"


def view(record):
    """A case's public view, without noise_std when the noise level is hidden."""
    return {key: value for key, value in record.items() if key != "noise_std"} if hidden() else record


def text(task_text):
    """A task text, with every mention of the noise level rewritten when it is hidden."""
    if not hidden():
        return task_text
    for old, new in REDACTIONS:
        task_text = task_text.replace(old, new)
    if "noise_std" in task_text:
        raise RuntimeError("a task text still mentions noise_std; extend noise_level.REDACTIONS")
    return task_text+(UNSEEN_NOTICE if os.environ.get(UNSEEN_ENV) == "1" else "")
