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
        "died": lambda d: d["discharge_disposition_id"].isin(DIED),
        "discharged_to_hospice": lambda d: d["discharge_disposition_id"].isin(HOSPICE),
        "not_discharged": lambda d: d["discharge_disposition_id"].isin(NOT_DISCHARGED),
        "under_20_years": lambda d: d["age"].isin(UNDER_20),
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



# Summarize the variables, including type, completeness and more.
def summarize_variables(data: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, column in data.items():
        counts = column.value_counts(normalize=True, dropna=False)
        rows[name] = {
            "dtype": str(column.dtype),
            "n_missing": column.isna().sum(),
            "missing_pct": round(column.isna().mean() * 100, 1),
            "n_unique": column.nunique(),
            "top_value": counts.index[0],
            "top_pct": round(counts.iloc[0] * 100, 1),
        }

    return pd.DataFrame.from_dict(rows, orient="index")



# All numeric variables.
NUMERIC = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"
]



# Groups of codes from data/IDS_mapping.csv.
ADMISSION_TYPE = {
    "Emergency": [1, 7],
    "Urgent": [2],
    "Elective": [3],
    "Unknown": [4, 5, 6, 8]
}
ADMISSION_SOURCE = {
    "Emergency room": [7],
    "Referral": [1, 2, 3],
    "Transfer": [4, 5, 6, 10, 22, 25],
    "Other/unknown": [8, 9, 11, 13, 14, 17, 20]
}
DISCHARGE_DISPOSITION = {
    "Home": [1],
    "Home with care": [6, 8],
    "Nursing facility": [3, 4, 15, 24],
    "Other inpatient facility": [2, 5, 22, 23, 27, 28],
    "Left against medical advice": [7],
    "Other/unknown": [10, 16, 17, 18, 25]
}

# Groups of admitting physician specialties. Missing values are filled with "Unknown" beforehand.
MEDICAL_SPECIALTY = {
    "General internal medicine": ["InternalMedicine", "Hospitalist"],
    "Family/general practice": ["Family/GeneralPractice"],
    "Emergency/trauma": ["Emergency/Trauma"],
    "Cardiology": ["Cardiology"],
    "Nephrology": ["Nephrology"],
    "Other internal subspecialty": [
        "Pulmonology", "Gastroenterology", "Oncology", "Hematology/Oncology", "Hematology",
        "Endocrinology", "Endocrinology-Metabolism", "InfectiousDiseases", "Rheumatology",
        "AllergyandImmunology"
    ],
    "Surgery": [
        "Surgery-General", "Surgery-Cardiovascular/Thoracic", "Surgery-Cardiovascular",
        "Surgery-Thoracic", "Surgery-Vascular", "Surgery-Neuro", "Surgery-Plastic",
        "Surgery-PlasticwithinHeadandNeck", "Surgery-Colon&Rectal", "Surgery-Maxillofacial",
        "Surgeon", "SurgicalSpecialty", "Proctology", "Urology", "Otolaryngology",
        "Ophthalmology"
    ],
    "Orthopedics": [
        "Orthopedics", "Orthopedics-Reconstructive", "Podiatry", "SportsMedicine"
    ],
    "Obstetrics/gynecology": [
        "ObstetricsandGynecology", "Obstetrics", "Gynecology",
        "Obsterics&Gynecology-GynecologicOnco", "Perinatology"
    ],
    "Neurology/psychiatry": [
        "Neurology", "Neurophysiology", "Psychiatry", "Psychiatry-Child/Adolescent",
        "Psychiatry-Addictive", "Psychology"
    ],
    "Other": [
        "Radiologist", "Radiology", "PhysicalMedicineandRehabilitation", "Pediatrics",
        "Pediatrics-Neurology", "Pediatrics-Pulmonology", "Osteopath", "Pathology",
        "Anesthesiology", "Dermatology", "Dentistry", "Speech", "Resident", "DCPTEAM",
        "OutreachServices"
    ],
    "Unknown": ["Unknown", "PhysicianNotFound"]
}

# Replace codes with the name of their group.
def group_codes(codes: pd.Series, groups: dict[str, list[int]] | dict[str, list[str]]) -> pd.Series:
    mapping = {code: name for name, members in groups.items() for code in members}

    unmapped = set(codes) - set(mapping)
    if unmapped:
        raise ValueError(f"{codes.name}: unmapped codes {sorted(unmapped)}")

    return codes.map(mapping)

# Age bands of the cohort in ascending order.
AGE_BANDS = [
    "[20-30)", "[30-40)", "[40-50)", "[50-60)",
    "[60-70)", "[70-80)", "[80-90)", "[90-100)"
]

# Group administrative codes and specialties, encode age and harmonize missing values.
def clean_variables(cohort: pd.DataFrame) -> pd.DataFrame:
    return cohort.assign(
        race=cohort["race"].fillna("Unknown"),
        gender=cohort["gender"].mask(cohort["gender"] == "Unknown/Invalid"),
        age=cohort["age"].map({band: rank for rank, band in enumerate(AGE_BANDS)}).astype(int),
        medical_specialty=group_codes(cohort["medical_specialty"].fillna("Unknown"), MEDICAL_SPECIALTY),
        A1Cresult=cohort["A1Cresult"].replace("None", "Not measured"),
        max_glu_serum=cohort["max_glu_serum"].replace("None", "Not measured"),
        admission_type=group_codes(cohort["admission_type_id"], ADMISSION_TYPE),
        admission_source=group_codes(cohort["admission_source_id"], ADMISSION_SOURCE),
        discharge_disposition=group_codes(cohort["discharge_disposition_id"], DISCHARGE_DISPOSITION)
    ).drop(columns=["admission_type_id", "admission_source_id", "discharge_disposition_id"])



# ICD-9 code ranges from Strack et al. (2014), Table 2. All other codes are grouped as "Other".
DIAGNOSIS = {
    "Circulatory": [(390, 459), (785, 785)],
    "Respiratory": [(460, 519), (786, 786)],
    "Digestive": [(520, 579), (787, 787)],
    "Diabetes": [(250, 250)],
    "Injury": [(800, 999)],
    "Musculoskeletal": [(710, 739)],
    "Genitourinary": [(580, 629), (788, 788)],
    "Neoplasms": [(140, 239)]
}

# Replace ICD-9 codes with the name of their diagnosis group.
def group_diagnoses(codes: pd.Series) -> pd.Series:
    # E and V codes are not numeric and therefore remain "Other".
    category = pd.to_numeric(codes, errors="coerce") // 1

    groups = pd.Series("Other", index=codes.index, name=codes.name)
    for name, ranges in DIAGNOSIS.items():
        for low, high in ranges:
            groups[category.between(low, high)] = name

    return groups.mask(codes.isna(), "Unknown")

# Group the primary diagnosis and merge both secondary diagnoses into 0/1 indicators.
def merge_diagnoses(data: pd.DataFrame) -> pd.DataFrame:
    diag_2 = group_diagnoses(data["diag_2"])
    diag_3 = group_diagnoses(data["diag_3"])
    secondary = {
        f"secondary_{name.lower()}": ((diag_2 == name) | (diag_3 == name)).astype(int)
        for name in [*DIAGNOSIS, "Other"]
    }

    return data.assign(
        diag_1=group_diagnoses(data["diag_1"]), **secondary
    ).drop(columns=["diag_2", "diag_3"])



# Combination drugs and their components.
COMBINATIONS = {
    "glyburide-metformin": ["glyburide", "metformin"],
    "glipizide-metformin": ["glipizide", "metformin"],
    "glimepiride-pioglitazone": ["glimepiride", "pioglitazone"],
    "metformin-rosiglitazone": ["metformin", "rosiglitazone"],
    "metformin-pioglitazone": ["metformin", "pioglitazone"],
}

# Assign combination medications to their components.
def assign_combined_medications(data: pd.DataFrame) -> pd.DataFrame:
    merged = data.copy()
    for combination, components in COMBINATIONS.items():
        for component in components:
            merged[component] = merged[component].mask(
                merged[component] == "No", merged[combination]
            )
    return merged.drop(columns=list(COMBINATIONS))



# Oral medications retained as predictors.
ORAL_MEDICATIONS = [
    "metformin", "repaglinide", "glimepiride", "glipizide",
    "glyburide", "pioglitazone", "rosiglitazone"
]

# Reduce oral medications to used (1) or not used (0).
def binarize_medications(data: pd.DataFrame) -> pd.DataFrame:
    return data.assign(
        **{name: (data[name] != "No").astype(int) for name in ORAL_MEDICATIONS}
    )



# Variables not considered as predictors.
EXCLUDED_VARIABLES = ["weight", "payer_code", "change", "diabetesMed"]

# Medications used in less than 1 % of stays.
RARE_MEDICATIONS = [
    "nateglinide", "acarbose", "chlorpropamide", "tolazamide", "miglitol",
    "tolbutamide", "troglitazone", "acetohexamide", "examide", "citoglipton"
]

# Remove variables that are not considered as predictors.
def drop_variables(data: pd.DataFrame) -> pd.DataFrame:
    return data.drop(columns=EXCLUDED_VARIABLES + RARE_MEDICATIONS)
