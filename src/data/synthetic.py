"""
Fake SBA-style loans for tests and CI (GitHub Actions can't download 1 GB of
real data on every push).

Run:  python -m src.data.synthetic   -> writes data/interim/loans_labeled (FAKE)
Only use this to check the pipeline runs. Never report metrics from it.

LEARN: `np.random.default_rng(seed)` gives reproducible random numbers -
the same seed always produces the same "random" data, so tests are stable.
The default probability is built from a made-up logistic formula, so the
model has a real (but fake) signal to find.
"""
import numpy as np
import pandas as pd

AGES = ["Existing or more than 2 years old", "New Business or 2 years or less",
        "Startup, Loan Funds will Open Business", "Change of Ownership", "Unanswered"]
STATES = ["CO", "CA", "TX", "NY", "FL", "IL", "WA", "GA"]
NAICS = ["722511", "541110", "238220", "445110", "811111", "621210", "484121", "531120"]


def make_loans(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    program = rng.choice(["7A", "504"], n, p=[0.85, 0.15])
    gross = np.round(np.exp(rng.normal(12, 1.1, n)), -3)
    term = rng.choice([60, 84, 120, 240, 300], n, p=[0.2, 0.2, 0.35, 0.15, 0.1])
    age = rng.choice(AGES, n, p=[0.6, 0.15, 0.1, 0.1, 0.05])
    naics = rng.choice(NAICS, n)
    state = rng.choice(STATES, n)
    lender_state = np.where(rng.random(n) < 0.8, state, rng.choice(STATES, n))
    rate = np.round(rng.normal(8, 2, n).clip(3, 15), 2)
    fy = rng.integers(1995, 2018, n)

    logit = (-2.0 - 0.08 * (term - 120) / 12 + 1.3 * (age == AGES[2]) + 0.8 * (age == AGES[1])
             + 1.0 * (naics == "722511") + 0.2 * (rate - 8) - 0.6 * (lender_state == state)
             + 0.6 * ((fy >= 2005) & (fy <= 2008)))
    default = rng.random(n) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame({
        "program_type": program,
        "grossapproval": gross,
        "sbaguaranteedapproval": np.where(program == "7A", gross * rng.choice([0.5, 0.75, 0.85], n), np.nan),
        "thirdpartydollars": np.where(program == "504", gross * 1.2, np.nan),
        "terminmonths": term,
        "initialinterestrate": np.where(program == "7A", rate, np.nan),
        "fixedorvariableinterestind": rng.choice(["F", "V"], n, p=[0.3, 0.7]),
        "naicscode": naics,
        "businesstype": rng.choice(["CORPORATION", "INDIVIDUAL", "PARTNERSHIP"], n, p=[0.7, 0.2, 0.1]),
        "businessage": age,
        "franchisecode": np.where(rng.random(n) < 0.1, "F1234", None),
        "projectstate": state,
        "bankstate": np.where(program == "7A", lender_state, None),
        "cdcstate": np.where(program == "504", lender_state, None),
        "jobssupported": rng.poisson(8, n),
        "revolverstatus": (rng.random(n) < 0.1).astype(int),
        "subpgmdesc": np.where(
            program == "7A", rng.choice(["GUARANTY", "FA$TRK (SMALL BUSINESS EXPRESS)"], n), "SALE-LEASEBACK"
        ),
        "deliverymethod": rng.choice(["PLP", "SBX", "OTHER 7A", "504"], n),
        "approvalfiscalyear": fy,
        "loanstatus": np.where(default, "CHGOFF", "PIF"),
        "default": default.astype("int8"),
    })
    return df


if __name__ == "__main__":
    from src.config import INTERIM_DIR
    from src.utils.io import save_frame
    path = save_frame(make_loans(60000), INTERIM_DIR / "loans_labeled")
    print(f"Wrote FAKE demo data to {path}. Re-run src.data.make_dataset on real data before reporting results.")
