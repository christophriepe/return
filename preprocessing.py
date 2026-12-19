import hashlib
import pandas as pd


# Verify that the correct dataset file is being used.
def verify_file(path: str, expected: str) -> None:
    with open(path, "rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected checksum for {path}: {actual}")


# Codes from data/IDS_mapping.csv (discharge_disposition_id)
DIED = [11, 19, 20, 21]
HOSPICE = [13, 14]
NOT_DISCHARGED = [9, 12]

UNDER_20 = ["[0-10)", "[10-20)"]

# Apply the exclusion criteria and derive 30-day-readmission.
def build_cohort(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    criteria = {
        "Died": lambda d: d["discharge_disposition_id"].isin(DIED),
        "Discharged to hospice": lambda d: d["discharge_disposition_id"].isin(HOSPICE),
        "Not discharged": lambda d: d["discharge_disposition_id"].isin(NOT_DISCHARGED),
        "Under 20 years": lambda d: d["age"].isin(UNDER_20),
    }

    cohort = raw
    steps = [("All stays", 0, 0, len(cohort))]
    for name, is_excluded in criteria.items():
        excluded = is_excluded(cohort)
        cohort = cohort.loc[~excluded]
        steps.append((name, excluded.sum(), len(raw) - len(cohort), len(cohort)))

    cohort = cohort.assign(
        readmit_30d=lambda d: (d["readmitted"] == "<30").astype(int)
    ).drop(columns="readmitted")

    flow = pd.DataFrame(steps, columns=["step", "excluded", "excluded_total", "remaining"])

    return cohort, flow
