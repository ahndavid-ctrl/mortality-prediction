# Data Access Statement

## Source and ownership

This project uses the **ILEC 2009-2018 individual life insurance mortality experience data** published by the
**Society of Actuaries (SOA)** with the *2017 Individual Life Insurance Mortality Experience Report*. The SOA owns
the data and the report. The SOA contracted with MIB's Actuarial and Statistical Research Group to collect, validate
and compile the underlying company submissions.

- Source page: https://www.soa.org/resources/research-reports/2021/2017-mortality-experience/
- File used: **"ILEC 2009-18 CSV file"** (ZIP, about 7.4 GB), the only download on that page covering 2009-2018.
  It unzips to `ILEC 2009-18 20210528.csv` (about 24 GB).

The data is free to download from the SOA website. No account or purchase was required when it was obtained.

## How to get the data

1. Go to the source page above and download **ILEC 2009-18 CSV file**.
2. Unzip it into this folder (next to `helper_functions.py`).
3. Convert the CSV to parquet as `ilec_2009_2018.parquet` (the path set in `static_params.py`,
   `ILEC_DATA_FILEPATH`). The notebook reads the parquet through `load_ilec_data`, which loads only the columns in
   `LOAD_COLS`.

The conversion from CSV to parquet was done with Python (pandas / pyarrow) and is not part of this project's code.
Any CSV-to-parquet conversion that keeps the original column names and values will work.

## Terms of use and redistribution

The data is used under the SOA website terms of use (https://www.soa.org/legal/about-terms-cond-website/). Those
terms state that content and databases on the site "are the property of SOA ... and are protected by copyright",
that users "may save and use information contained on the Website only for personal or other non-commercial,
educational purposes", and that users may not "reproduce or publicly display, perform, distribute or otherwise use
any of the information or materials ... for any public or commercial purpose" without the SOA's prior written
permission (requests: customerservice@soa.org). The source page itself carries no separate data license.

Accordingly:

- **The raw data is not redistributed with this project.** `ILEC 2009-18 20210528.csv` and
  `ilec_2009_2018.parquet` must not be shared or uploaded; anyone reproducing the work downloads the data directly
  from the SOA.
- The cell-level files written by the notebook (`output/count_model_results.csv`, `output/amount_model_results.csv`)
  are aggregations of the SOA data and are treated the same way: kept local, not published.
- Charts, summary statistics and model results are shown for non-commercial, educational purposes, with the SOA
  credited as the data source.
- The SOA provides the data "as is" and makes no warranty of its accuracy. All analysis and conclusions here are
  the author's own and are not endorsed by the SOA.

Suggested citation: Society of Actuaries, *2017 Individual Life Insurance Mortality Experience Report* and ILEC
2009-18 data file, https://www.soa.org/resources/research-reports/2021/2017-mortality-experience/.

Terms checked on 2026-12-13. Check the SOA terms again before any commercial or public use.
