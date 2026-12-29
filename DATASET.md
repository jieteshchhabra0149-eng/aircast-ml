# Dataset and attribution

**Beijing Multi-Site Air Quality**, Song Chen (2017), UCI Machine Learning Repository.
DOI: [10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G).
Official dataset page: https://archive.ics.uci.edu/dataset/501/beijingmultisiteairqualitydata

UCI lists the dataset as CC BY 4.0: https://creativecommons.org/licenses/by/4.0/.
The original measurements are from Beijing's environmental monitoring sites and matching weather-station observations. The official four-year dataset contains 420,768 hourly station records from March 2013 through February 2017; this project creates supervised forecast examples from a causal 48-hour lookback.

The benchmark downloads the official archive only on demand, verifies its SHA-256, and extracts the twelve station files in memory. Downloaded records are ignored by Git. The derived charts and metric CSVs are evaluations of the trained models, not raw data or a new dataset. No data from the AquaSense manuscript or any private research are included.

The preprocessing uses forward filling for up to six hours within each station, training-only fallback medians and scale statistics, and explicit missingness indicators. Ground-truth labels must be observed at both forecast horizons; missing target measurements are never filled. Wind direction is omitted, the remaining numeric sensor/meteorology fields are historical only, and time-of-day, day-of-year and station encodings are added.

Input-integrity rules: required numeric readings must be real, timestamps unique, timezone-naive and on whole hours. Missing hourly rows are reindexed as missing values. Both signs of infinity are treated as missing before causal filling; negative pollutants are invalid. Labels are never imputed. Audit counts for infinities and negative pollutant readings are separate from the total post-sanitization missing counts.
