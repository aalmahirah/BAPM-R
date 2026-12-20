"""
Check whether the IAT feature in this CICIoT2023 copy holds a capture-clock value.
Read-only: it reads test.csv and writes a short report next to this script.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = r"D:\Dataset CICIoT2023\Test Data\CICIOT23\test\test.csv"
REPORT = os.path.join(HERE, "IAT_check_report.txt")

lines = []
def out(text=""):
    print(text)
    lines.append(str(text))

header = pd.read_csv(CSV_PATH, nrows=0).columns.tolist()
out("Columns (%d):" % len(header))
out(", ".join(header))

label_col = None
for c in ["attack_label", "label", "Label", "class", "target", "attack"]:
    if c in header:
        label_col = c
        break
out("\nLabel column: %s" % label_col)

wanted = [c for c in ["IAT", "Number", label_col] if c and c in header]
parts = []
for chunk in pd.read_csv(CSV_PATH, usecols=wanted, chunksize=500000, low_memory=False):
    parts.append(chunk)
df = pd.concat(parts, ignore_index=True)
out("Rows read: %d" % len(df))

if label_col:
    lab = df[label_col].astype(str).str.lower()
    df["is_benign"] = lab.str.contains("benign") | lab.str.contains("normal")
else:
    df["is_benign"] = False

if "IAT" in df.columns:
    iat = pd.to_numeric(df["IAT"], errors="coerce")
    out("\nIAT overall: min=%.6g  median=%.6g  max=%.6g" % (iat.min(), iat.median(), iat.max()))
    for name, mask in [("Benign", df["is_benign"]), ("Attack", ~df["is_benign"])]:
        s = iat[mask]
        if len(s):
            out("IAT %-6s: n=%d  min=%.6g  median=%.6g  max=%.6g" % (name, len(s), s.min(), s.median(), s.max()))
    out("Share of IAT values above 1,000,000: %.4f" % (iat > 1e6).mean())
    out("Share of IAT values above 80,000,000: %.4f" % (iat > 8e7).mean())

if "Number" in df.columns:
    num = pd.to_numeric(df["Number"], errors="coerce")
    for name, mask in [("Benign", df["is_benign"]), ("Attack", ~df["is_benign"])]:
        s = num[mask]
        if len(s):
            out("\nNumber %s, most common values:" % name)
            out(s.round(3).value_counts().head(8).to_string())

with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\nReport saved to:", REPORT)
