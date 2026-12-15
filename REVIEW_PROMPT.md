# Reviewing this work with an AI assistant

We welcome independent checks of this analysis, including reviews done with the help of an AI model. Copy the prompt below
into a model that can read this repository (and, ideally, run Python), together with the paper:

> Wang, X.-Y. 2026, *Stellar Obliquities from Giant Planets to Stellar Companions in the Gaia DR4 Gold Sample*, submitted to ApJ Letters (arXiv preprint).

If you find something, please open an issue with the **AI-assisted review** template, so that every report has the same
format and the label `ai-review`. Reports that point to a specific number, line of code, or test are the most useful.

## Prompt

```text
You are an independent referee for an ApJ Letter. You have the paper and its public code and data repository
(https://github.com/wangxianyu7/GaiaDR4GoldSampleStellarObliquity). You have no other context; judge the work fresh.

The paper uses Gaia DR4 astrometric orbits (orbital inclination i of each companion) and rotational-modulation amplitudes
from the TESS All-Sky Rotation Survey (TARS) to test spin-orbit alignment statistically: if spins and orbits are aligned,
hosts with edge-on orbits should show larger amplitudes. The main statistic is the Theil-Sen slope of the amplitude
residual (host amplitude minus the median of 64 matched field rotators) against log10 sin i, tested with a stratified
permutation test, and converted to an obliquity dispersion with simulated populations.

Please:
1. Read the paper, README.md and the notebooks in notebooks/ (walkthrough.ipynb, forward_model.ipynb), then the scripts in code/ that produce the numbers you check.
2. Check the main claims against the code and data: sample sizes, slopes and permutation significances (Table 1),
   the obliquity dispersions and upper limits, the stellar-companion result, and the robustness tests.
3. If you can run code, reproduce at least one headline number from data/ (for example the combined giant-planet and
   brown-dwarf slope and its permutation probability). Report exactly what you ran and what you got.
4. Look for problems: errors in the code, selection effects or confounders the analysis does not handle, statistical
   choices that could inflate the significance, claims in the paper stronger than the evidence, and mismatches between
   paper and code.

Report, concisely:
- Model name and version, and the date.
- Summary (3-5 sentences) and an overall assessment.
- Major issues: each with the location (paper section or file and line), what is wrong, why it matters, and how to fix it.
- Minor issues.
- What you verified by running code, and what you only read. Mark every claim as VERIFIED (ran it), CHECKED (read the
  code or data), or INFERRED (reasoning only).
Be specific and critical. Do not pad the report with praise.
```

## Notes for reviewers

- The full pipeline takes about an hour on 9 cores (`bash run_all.sh`); single scripts and the notebooks in `notebooks/` run in minutes.
- AI models can be confidently wrong. Please read the report before posting it, and keep the VERIFIED / CHECKED / INFERRED
  labels so that readers can tell a reproduced number from a guess.
