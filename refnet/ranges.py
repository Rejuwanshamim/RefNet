"""Clinical reference intervals used as priors by RefNet.

Each entry maps a dataset column to a reference specification:
    "range": (lower, upper)                  -- sex-independent interval, or
    "range": {"M": (l, u), "F": (l, u)}      -- sex-specific interval
    "log":   True if the analyte is approximately log-normally distributed
             in healthy populations (the range-relative coordinate is then
             computed on the log scale)
    "unit":  measurement unit as stored in the dataset
    "src":   key of the source of the interval (see SOURCES)

Intervals are standard adult reference intervals in the units of each
dataset. They are *priors*: RefNet learns bounded, regularised corrections.
"""

SOURCES = {
    "IFCC": "IFCC common reference intervals for enzymes (Ceriotti et al., Clin Chem Lab Med 2010)",
    "ACG": "ACG clinical guideline: evaluation of abnormal liver chemistries (Kwo et al., Am J Gastroenterol 2017)",
    "ADA": "ADA classification and diagnosis of diabetes (Diabetes Care)",
    "ATA": "AACE/ATA clinical practice guidelines for hypothyroidism (Garber et al., Thyroid 2012)",
    "HB": "WHO haemoglobin thresholds for anaemia / standard haematology intervals",
    "STD": "Standard adult laboratory reference intervals (general clinical chemistry)",
}

REFERENCE_RANGES = {
    # ---------------------------------------------------------------- CKD (UCI)
    "ckd": {
        "bp":   {"range": (60, 80), "log": False, "unit": "mmHg (diastolic)", "src": "STD"},
        "sg":   {"range": (1.005, 1.030), "log": False, "unit": "urine specific gravity", "src": "STD"},
        "bgr":  {"range": (70, 140), "log": True, "unit": "mg/dL (random glucose)", "src": "ADA"},
        "bu":   {"range": (15, 40), "log": True, "unit": "mg/dL (blood urea)", "src": "STD"},
        "sc":   {"range": (0.6, 1.2), "log": True, "unit": "mg/dL", "src": "STD"},
        "sod":  {"range": (135, 145), "log": False, "unit": "mEq/L", "src": "STD"},
        "pot":  {"range": (3.5, 5.0), "log": False, "unit": "mEq/L", "src": "STD"},
        "hemo": {"range": (12.0, 17.5), "log": False, "unit": "g/dL", "src": "HB"},
        "pcv":  {"range": (36, 52), "log": False, "unit": "%", "src": "STD"},
        "wc":   {"range": (4000, 11000), "log": True, "unit": "cells/uL", "src": "STD"},
        "rc":   {"range": (4.0, 5.9), "log": False, "unit": "10^6 cells/uL", "src": "STD"},
    },
    # ------------------------------------------------------- ILPD (conventional)
    "ilpd": {
        "TB":   {"range": (0.3, 1.2), "log": True, "unit": "mg/dL", "src": "ACG"},
        "DB":   {"range": (0.05, 0.3), "log": True, "unit": "mg/dL", "src": "ACG"},
        "ALK":  {"range": (44, 147), "log": True, "unit": "IU/L", "src": "STD"},
        "SGPT": {"range": {"M": (7, 33), "F": (7, 25)}, "log": True, "unit": "IU/L (ALT)", "src": "ACG"},
        "SGOT": {"range": (10, 40), "log": True, "unit": "IU/L (AST)", "src": "STD"},
        "TP":   {"range": (6.0, 8.3), "log": False, "unit": "g/dL", "src": "STD"},
        "ALB":  {"range": (3.5, 5.0), "log": False, "unit": "g/dL", "src": "STD"},
        "AG":   {"range": (1.1, 2.5), "log": False, "unit": "ratio", "src": "STD"},
    },
    # --------------------------------------------------------------- HCV (SI)
    "hcv": {
        "ALB":  {"range": (35, 52), "log": False, "unit": "g/L", "src": "STD"},
        "ALP":  {"range": {"M": (40, 129), "F": (35, 104)}, "log": True, "unit": "U/L", "src": "STD"},
        "ALT":  {"range": {"M": (9, 59), "F": (8, 41)}, "log": True, "unit": "U/L", "src": "IFCC"},
        "AST":  {"range": (11, 34), "log": True, "unit": "U/L", "src": "IFCC"},
        "BIL":  {"range": (3.4, 20.5), "log": True, "unit": "umol/L", "src": "STD"},
        "CHE":  {"range": {"M": (5.3, 12.9), "F": (4.3, 11.3)}, "log": False, "unit": "kU/L", "src": "STD"},
        "CHOL": {"range": (3.0, 5.2), "log": False, "unit": "mmol/L", "src": "STD"},
        "CREA": {"range": {"M": (62, 106), "F": (44, 80)}, "log": True, "unit": "umol/L", "src": "STD"},
        "GGT":  {"range": {"M": (12, 68), "F": (6, 40)}, "log": True, "unit": "U/L", "src": "IFCC"},
        "PROT": {"range": (64, 83), "log": False, "unit": "g/L", "src": "STD"},
    },
    # ------------------------------------------------------------ Pima diabetes
    "pima": {
        "Glucose":       {"range": (70, 140), "log": False, "unit": "mg/dL (2-h OGTT)", "src": "ADA"},
        "BloodPressure": {"range": (60, 80), "log": False, "unit": "mmHg (diastolic)", "src": "STD"},
        "Insulin":       {"range": (16, 166), "log": True, "unit": "uU/mL (2-h serum)", "src": "STD"},
        "BMI":           {"range": (18.5, 24.9), "log": False, "unit": "kg/m^2", "src": "STD"},
    },
    # ------------------------------------------------------- Thyroid (Garavan)
    "thyroid": {
        "TSH_reading":  {"range": (0.45, 4.12), "log": True, "unit": "mU/L", "src": "ATA"},
        "T3_reading":   {"range": (0.9, 2.8), "log": False, "unit": "nmol/L", "src": "STD"},
        "T4_reading":   {"range": (60, 150), "log": False, "unit": "nmol/L (total T4)", "src": "STD"},
        "thyrox_util_rate_T4U_reading": {"range": (0.7, 1.2), "log": False, "unit": "ratio", "src": "STD"},
        "FTI_reading":  {"range": (60, 150), "log": False, "unit": "index", "src": "STD"},
    },
}
