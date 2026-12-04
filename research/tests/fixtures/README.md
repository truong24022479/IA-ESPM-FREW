# Test fixture

`us_sample.csv`: 1,200 firms (300 that filed for bankruptcy, 900 that did not), all their
firm-years, drawn at random (seed 7) from `research/data/us_firms.csv` as written by `iaesp data us`,
values rounded to 4 significant digits.  Used by the test-suite and the CI smoke run.

Source: Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A.
(2022). Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and
Benchmarks. *Future Internet*, 14(8), 244. https://github.com/sowide/bankruptcy_dataset
Licensed CC BY 4.0; derived (ratios computed, decimal points restored, financial firms removed).
