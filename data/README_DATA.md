# Primary Archival Dataset (`Speed Dating Data.csv`)

## Required File Location
Place the raw Fisman, Iyengar, Kamenica & Simonson (2006) Columbia Speed Dating CSV at:

```text
data/Speed Dating Data.csv
```

*(Note: `src/data_loader.py` also recursively checks `.`, `data/`, `raw/`, and `datasets/` case-insensitively.)*

## Expected Archival Properties
- **Filename:** `Speed Dating Data.csv`
- **Encoding:** `ISO-8859-1` (`latin-1`)
- **Dimensions:** `8,378` dyadic date rows × `195` columns
- **Participants (`iid`):** `551` unique participants across `21` experimental waves
- **Required Columns Verified on Load:** `iid`, `pid`, `wave`, `gender`, `dec`, `dec_o`, `match`, `attr_o`, `sinc_o`, `intel_o`, `fun_o`, `amb_o`, `shar_o`, `prob_o`

## Official Download Sources
1. **Kaggle — Speed Dating Experiment:**
   https://www.kaggle.com/datasets/annavictoria/speed-dating-experiment
2. **Columbia University Statistics Archive (Gelman & Hill ARM):**
   http://www.stat.columbia.edu/~gelman/arm/examples/speed.dating/

## Scientific Integrity Policy
`src/data_loader.py` **never** performs hidden downloads and **never** synthesizes fake rows. If `Speed Dating Data.csv` is missing, the pipeline halts immediately with an explicit inventory of workspace files.
