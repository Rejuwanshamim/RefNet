"""Loaders for the five public laboratory-test disease datasets.

All loaders return a ``TabularDataset`` with
    X          : pandas.DataFrame of features (NaN = missing)
    y          : numpy int array (1 = disease, 0 = control)
    lab_cols   : columns with a clinical reference interval (see ranges.py)
    other_cols : remaining (demographic / binary / ordinal) columns
    sex        : numpy array of 'M'/'F' (or None when unavailable)
"""
from dataclasses import dataclass
import os

import numpy as np
import pandas as pd

from .ranges import REFERENCE_RANGES

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")


@dataclass
class TabularDataset:
    name: str
    disease: str
    X: pd.DataFrame
    y: np.ndarray
    lab_cols: list
    other_cols: list
    sex: object = None

    @property
    def ranges(self):
        return REFERENCE_RANGES[self.name]

    def bounds(self, idx=None):
        """Per-sample prior lower/upper bounds for every lab column -> (n, J) arrays."""
        n = len(self.X) if idx is None else len(idx)
        sex = None if self.sex is None else (self.sex if idx is None else self.sex[idx])
        lo = np.zeros((n, len(self.lab_cols)), dtype=np.float32)
        hi = np.zeros_like(lo)
        for j, c in enumerate(self.lab_cols):
            r = self.ranges[c]["range"]
            if isinstance(r, dict):
                if sex is None:
                    l = min(r["M"][0], r["F"][0]); u = max(r["M"][1], r["F"][1])
                    lo[:, j], hi[:, j] = l, u
                else:
                    lo[:, j] = np.where(sex == "F", r["F"][0], r["M"][0])
                    hi[:, j] = np.where(sex == "F", r["F"][1], r["M"][1])
            else:
                lo[:, j], hi[:, j] = r
        return lo, hi

    def log_flags(self):
        return np.array([self.ranges[c]["log"] for c in self.lab_cols], dtype=bool)

    def subset(self, idx):
        return TabularDataset(self.name, self.disease, self.X.iloc[idx].reset_index(drop=True),
                              self.y[idx], self.lab_cols, self.other_cols,
                              None if self.sex is None else self.sex[idx])


def _num(s):
    return pd.to_numeric(s.astype(str).str.strip().replace({"?": np.nan, "nan": np.nan, "": np.nan}),
                         errors="coerce")


def load_ckd():
    df = pd.read_csv(os.path.join(RAW, "kidney_disease.csv"))
    for c in ["pcv", "wc", "rc"]:
        df[c] = _num(df[c])
    y = (df["classification"].astype(str).str.strip() == "ckd").astype(int).values
    binmap = {"rbc": "abnormal", "pc": "abnormal", "pcc": "present", "ba": "present",
              "htn": "yes", "dm": "yes", "cad": "yes", "appet": "poor", "pe": "yes", "ane": "yes"}
    for c, pos in binmap.items():
        s = df[c].astype(str).str.strip()
        df[c] = np.where(s.isin(["nan", "?", ""]), np.nan, (s == pos).astype(float))
    lab = list(REFERENCE_RANGES["ckd"].keys())
    other = ["age", "al", "su"] + list(binmap.keys())
    X = df[lab + other].astype(float)
    return TabularDataset("ckd", "Chronic kidney disease", X, y, lab, other, None)


def load_ilpd():
    df = pd.read_csv(os.path.join(RAW, "ILPD.csv"))
    y = (df["LABEL"] == 1).astype(int).values           # 1 = liver patient
    sex = np.where(df["GENDER"] == 2, "F", "M")
    df["female"] = (sex == "F").astype(float)
    lab = list(REFERENCE_RANGES["ilpd"].keys())
    other = ["AGE", "female"]
    return TabularDataset("ilpd", "Liver disease", df[lab + other].astype(float), y, lab, other, sex)


def load_hcv():
    df = pd.read_csv(os.path.join(RAW, "hcvdat0.csv"), index_col=0)
    df = df[df["Category"] != "0s=suspect Blood Donor"].reset_index(drop=True)
    y = (df["Category"] != "0=Blood Donor").astype(int).values  # hepatitis / fibrosis / cirrhosis
    sex = np.where(df["Sex"] == "f", "F", "M")
    df["female"] = (sex == "F").astype(float)
    lab = list(REFERENCE_RANGES["hcv"].keys())
    other = ["Age", "female"]
    return TabularDataset("hcv", "Hepatitis C liver disease", df[lab + other].astype(float), y, lab, other, sex)


def load_pima():
    cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
            "DiabetesPedigreeFunction", "Age", "Outcome"]
    df = pd.read_csv(os.path.join(RAW, "pima-indians-diabetes.data.csv"), header=None, names=cols)
    for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        df.loc[df[c] == 0, c] = np.nan                    # physiologically impossible zeros
    y = df["Outcome"].values.astype(int)
    lab = list(REFERENCE_RANGES["pima"].keys())
    other = ["Pregnancies", "SkinThickness", "DiabetesPedigreeFunction", "Age"]
    sex = np.array(["F"] * len(df))
    return TabularDataset("pima", "Type 2 diabetes", df[lab + other].astype(float), y, lab, other, sex)


def load_thyroid():
    import pyreadr
    df = pyreadr.read_r(os.path.join(RAW, "thyroid_disease.rda"))["thyroid_disease"]
    y = (df["ThryroidClass"] == "sick").astype(int).values
    sex = np.where(df["patient_gender"] == 1, "F", "M")
    lab = list(REFERENCE_RANGES["thyroid"].keys())
    binary = ["presc_thyroxine", "queried_why_on_thyroxine", "presc_anthyroid_meds", "sick", "pregnant",
              "thyroid_surgery", "radioactive_iodine_therapyI131", "query_hypothyroid", "query_hyperthyroid",
              "lithium", "goitre", "tumor", "hypopituitarism", "psych_condition"]
    df = df.rename(columns={"sick": "sick_flag"})
    binary = ["sick_flag" if b == "sick" else b for b in binary]
    ref = pd.get_dummies(df["ref_src"].astype(str), prefix="ref").astype(float)
    X = pd.concat([df[lab + ["patient_age", "patient_gender"] + binary].astype(float), ref], axis=1)
    other = ["patient_age", "patient_gender"] + binary + list(ref.columns)
    return TabularDataset("thyroid", "Sick-euthyroid / thyroid illness", X, y, lab, other, sex)


LOADERS = {"ckd": load_ckd, "ilpd": load_ilpd, "hcv": load_hcv, "pima": load_pima, "thyroid": load_thyroid}


def load(name):
    return LOADERS[name]()
