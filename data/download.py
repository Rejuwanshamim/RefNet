"""Download the five public datasets used in the RefNet study and verify their SHA-256 checksums.

Original sources (please cite them):
  CKD      UCI Chronic Kidney Disease (id 336), Rubini, Soundarapandian & Eswaran, 2015. doi:10.24432/C5G020
  ILPD     UCI Indian Liver Patient Dataset (id 225), Ramana & Venkateswarlu, 2012. doi:10.24432/C5D02C
  HCV      UCI HCV data (id 571), Lichtinghagen, Klawonn & Hoffmann, 2020. doi:10.24432/C5D612
  Pima     Pima Indians Diabetes (NIDDK), distributed via the UCI ML repository
  Thyroid  Garavan Institute thyroid data (UCI "Thyroid Disease", sick-euthyroid subset), as packaged
           in the CRAN package MLDataR (thyroid_disease)

The files are fetched from public GitHub mirrors so the pipeline is reproducible without accounts.
"""
import hashlib
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")

FILES = {
    "kidney_disease.csv": (
        "https://raw.githubusercontent.com/vineet416/chronic-kidney-disease-prediction/main/kidney_disease.csv",
        "835c57ec100db2d3751165fae615fec425caf444cca23bab6a853d4c08bf5556"),
    "hcvdat0.csv": (
        "https://raw.githubusercontent.com/F0nz0/Prediction-of-Hepatitis-C-risk-on-blood-samples-by-Support-Vector-Machines/main/hcvdat0.csv",
        "1b62c8453b7098b695c549b19cfe070458ce6b909f0e990b6cfce7ab3c44c273"),
    "pima-indians-diabetes.data.csv": (
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
        "6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af"),
    "thyroid_disease.rda": (
        "https://raw.githubusercontent.com/cran/MLDataR/master/data/thyroid_disease.rda",
        "8adf79cc056ee6285e5cb63a2c4ec7827acec7be0a333bb3aab7bcaa566c8e71"),
    "ILPD.csv": (
        "https://raw.githubusercontent.com/abhiroy96/indian-liver-patient-uci-dataset/master/ILPD.csv",
        "9d6a2b0aba4cb82094b5af085f05b72c4aead904cc338ffd4b0b9d82336055c7"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    os.makedirs(RAW, exist_ok=True)
    ok = True
    for name, (url, digest) in FILES.items():
        dst = os.path.join(RAW, name)
        if not os.path.exists(dst):
            print("downloading", name)
            try:
                urllib.request.urlretrieve(url, dst)
            except Exception as e:  # e.g. git-lfs or redirect issues: fall back to curl
                print("  urllib failed (%s), trying curl" % e)
                subprocess.run(["curl", "-sSfL", "-o", dst, url], check=True)
        got = sha256(dst)
        status = "OK" if got == digest else "CHECKSUM MISMATCH"
        ok &= got == digest
        print(f"{name:35s} {status}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
