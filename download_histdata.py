"""Download the free HistData.com "Generic ASCII" one-minute (M1) files for one currency pair.

HistData serves each yearly file through a small form: the year page contains a token (``tk``)
that is posted to ``/get.php``. This script reproduces that request, saves the zip and extracts
the CSV. A pause between requests keeps the load on the site low.

    python download_histdata.py --pair EURUSD --first 2000 --last 2024 --out-dir raw_histdata/EURUSD
    python aggregate_histdata.py --input-dir raw_histdata/EURUSD --pattern "DAT_ASCII_EURUSD_M1_*.csv" \
        --output data/eurusd_1h_ohlc.csv
    python build_features.py --input data/eurusd_1h_ohlc.csv --output data/eurusd_1h_features.csv

Years for which HistData offers no file are reported and skipped.
"""
import argparse
import re
import time
import urllib.parse
import urllib.request
import zipfile
from http.cookiejar import CookieJar
from pathlib import Path

BASE = "https://www.histdata.com"
PAGE = BASE + "/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{year}"
UA = "Mozilla/5.0 (research data download)"


def download_year(opener, pair, year, out_dir):
    csv = out_dir / f"DAT_ASCII_{pair.upper()}_M1_{year}.csv"
    if csv.exists():
        return "cached"
    url = PAGE.format(pair=pair.lower(), year=year)
    html = opener.open(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read().decode("utf8", "replace")
    form = re.search(r'<form id="file_down".*?</form>', html, re.S)
    if not form:
        return "no file offered"
    fields = dict(re.findall(r'name="(\w+)"[^>]*value="([^"]*)"', form.group(0)))
    req = urllib.request.Request(BASE + "/get.php", data=urllib.parse.urlencode(fields).encode(),
                                 headers={"User-Agent": UA, "Referer": url})
    data = opener.open(req, timeout=300).read()
    zpath = out_dir / f"HISTDATA_COM_ASCII_{pair.upper()}_M1_{year}.zip"
    zpath.write_bytes(data)
    if not zipfile.is_zipfile(zpath):
        zpath.unlink()
        return "response was not a zip file"
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.lower().endswith(".csv"):
                csv.write_bytes(z.read(name))
            elif name.lower().endswith(".txt"):                 # HistData status report (gaps per month)
                (out_dir / Path(name).name).write_bytes(z.read(name))
    zpath.unlink()
    return "downloaded"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True, help="e.g. EURUSD")
    ap.add_argument("--first", type=int, default=2000)
    ap.add_argument("--last", type=int, default=2024)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pause", type=float, default=3.0, help="seconds between requests")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    for y in range(a.first, a.last + 1):
        try:
            status = download_year(opener, a.pair, y, out)
        except Exception as e:                                   # network errors: report and continue
            status = f"error: {e}"
        print(f"{a.pair} {y}: {status}", flush=True)
        if status == "downloaded":
            time.sleep(a.pause)
