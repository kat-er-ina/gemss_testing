"""Plan sec. 50.98: three public regression data sets with real responses, small enough to enumerate every feature set
(15, 17, 19 features). Used, with the same preparation, in Greenaway's thesis (2019, sec. 3.4.1 and Table 1): rows with
missing values dropped; UScrime logged except the 0/1 column So; factors as 0/1 columns; X and y standardised.
sigma = residual s.d. of the least-squares fit with all features (the true noise is unknown here).
Usage  public_sets.py --fetch     downloads the CSVs from the Rdatasets archive and checks their SHA-256
"""
import hashlib, os, sys, urllib.request
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(os.path.dirname(HERE), "results", "public_sets")
URL = "https://vincentarelbundock.github.io/Rdatasets/csv/"
SETS = dict(uscrime=("MASS/UScrime", "y", 47, 15, "b4ab0338a2f9cf40bfd7db1b76562fb4a88747ee352be52d204af6fb2d10fd36"),
            college=("ISLR/College", "Grad.Rate", 777, 17, "8b99c8015da8c3db26844d904b080e8807cad6c1b5c6e9d10187b312b35b89a6"),
            hitters=("ISLR/Hitters", "Salary", 263, 19, "fbbe109f430a9983858135405d0a0914758f1fa1eac6aec8b048ac3b1d12b019"))


def path(name):
    return os.path.join(DIR, SETS[name][0].split("/")[1] + ".csv")


def fetch():
    os.makedirs(DIR, exist_ok=True)
    for s, (u, *_, h) in SETS.items():
        if not os.path.exists(path(s)):
            urllib.request.urlretrieve(URL + u + ".csv", path(s))
        got = hashlib.sha256(open(path(s), "rb").read()).hexdigest()
        print(s, "ok" if got == h else f"CHECKSUM DIFFERS {got}")


def load(name):
    """(X standardised, y standardised, sigma, feature names)"""
    _, resp, n, p, h = SETS[name]
    assert hashlib.sha256(open(path(name), "rb").read()).hexdigest() == h, name
    d = pd.read_csv(path(name)).drop(columns="rownames").dropna()
    if name == "uscrime":
        for c in d.columns.drop("So"):
            d[c] = np.log(d[c].astype(float))
    y = d.pop(resp).to_numpy(float)
    X = pd.get_dummies(d, drop_first=True).astype(float)
    assert X.shape == (n, p), (name, X.shape)
    Z = X.to_numpy(); Z = (Z - Z.mean(0)) / Z.std(0); y = (y - y.mean()) / y.std()
    r = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return Z, y, float(np.sqrt(r @ r / (n - p - 1))), list(X.columns)


if __name__ == "__main__":
    if "--fetch" in sys.argv:
        fetch()
    for s in SETS:
        Z, y, sig, names = load(s)
        R = np.corrcoef(Z, rowvar=False) - np.eye(Z.shape[1])
        print(s, Z.shape, f"sigma {sig:.3f}, largest |correlation| {np.abs(R).max():.2f}")
