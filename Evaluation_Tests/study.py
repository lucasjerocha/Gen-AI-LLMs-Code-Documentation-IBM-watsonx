"""Offline summaries for the scenario panel and the independent Q&A audit."""
# Repository maintenance refresh: 2026-12-21
import argparse
import csv
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
QA = HERE / "qa_pair_eval_outputs"
SOURCES = ["Human", "Small LLM", "Large LLM"]
DIMS = ["Alignment", "Comprehensiveness", "Relevance", "Specificity", "Usefulness"]


def workbook_rows(path, sheet_name):
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    with zipfile.ZipFile(path) as book:
        shared = ET.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(node.itertext()) for node in shared.findall("m:si", ns)]
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        targets = {item.get("Id"): item.get("Target") for item in rels}
        sheet = next(item for item in workbook.findall(".//m:sheet", ns)
                     if item.get("name") == sheet_name)
        target = targets[sheet.get("{" + ns["r"] + "}id")]
        member = target.lstrip("/") if target.startswith("/") else "xl/" + target
        xml = ET.fromstring(book.read(member))
        for row in xml.findall(".//m:sheetData/m:row", ns):
            values = {}
            for cell in row.findall("m:c", ns):
                column = "".join(ch for ch in cell.get("r") if ch.isalpha())
                value = cell.findtext("m:v", "", ns)
                if cell.get("t") == "s" and value:
                    value = strings[int(value)]
                values[column] = value
            yield values


def read_panel():
    x = np.full((14, 6, 5, 3), np.nan)
    seen = set()
    path = HERE.parent / "Final Results" / "expert_ratings_raw.xlsx"
    for row in workbook_rows(path, "FINAL RESULTS"):
        try:
            prompt, expert = int(row["A"]), int(row["B"])
            source, dimension = row["C"], row["D"]
            score = row.get("E", "")
            key = (prompt-1, expert-1, DIMS.index(dimension), SOURCES.index(source))
        except (KeyError, ValueError):
            continue
        if key in seen or any(value < 0 or value >= limit for value, limit in zip(key, (14,6,5,3))):
            raise ValueError(key)
        seen.add(key)
        if score != "":
            x[key] = int(float(score))
    if len(seen) != x.size:
        raise ValueError("Unexpected panel dimensions")
    return x


def panel():
    x = read_panel()
    result = {}
    result["descriptive"] = {}
    for name, values in zip(DIMS+ ["Overall"], [*x.transpose(2,0,1,3), x.reshape(-1,3)]):
        result["descriptive"][name] = {
            source: dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v, ddof=1)),
                         n=int(np.isfinite(v).sum()))
            for source, v in zip(SOURCES, values.reshape(-1,3).T)}
    blocks = np.nanmean(x, axis=2).reshape(-1,3)
    friedman, p = stats.friedmanchisquare(*blocks.T)
    result["friedman"] = dict(n=len(blocks), chi_square=float(friedman),
                              p=float(p), kendall_w=float(friedman/(2*len(blocks))))
    kw, p_kw = stats.kruskal(*blocks.T)
    result["kruskal_wallis"] = dict(h=float(kw), p=float(p_kw),
                                    eta_squared=float((kw-2)/(blocks.size-3)))
    criterion_means = np.nanmean(x, axis=(0,1))
    means = criterion_means.mean(axis=0)/10
    result["equal_weight_values"] = dict(zip(SOURCES, map(float, means)))
    result["weight_sensitivity"] = {}
    for index, criterion in enumerate(DIMS):
        weights = np.full(5,.19)
        weights[index] = .24
        result["weight_sensitivity"][criterion] = dict(zip(SOURCES, map(float, weights @ criterion_means/10)))
    return result


def audit():
    scores = {}
    with (QA/"ragas_scores.jsonl").open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            rid = str(row["record"])
            if rid in scores or row["evaluation_source"] != "ragas_actual" or row["status"] != "scored":
                raise ValueError(rid)
            scores[rid] = row["faithfulness"]
    with (QA/"audit_labels.csv").open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames[2:]
        rows = list(reader)
    ids = {r["record"] for r in rows}
    labels = np.array([[int(r[k]) for k in fields] for r in rows])
    if (len(ids) != len(rows) or labels.shape != (500,5) or not np.isin(labels,[0,1]).all()
            or any(not .9 <= scores[k] <= 1 for k in ids)):
        raise ValueError("Invalid audit sample")
    totals = labels.sum(1)
    result = dict(pairs=len(ids), dois=len({r["source_doi"].strip().lower() for r in rows if r["source_doi"]}),
                  passes=dict(zip(fields, labels.sum(0).tolist())), checks=labels.size,
                  passed=int(labels.sum()), rate=labels.mean(), all_five=int(sum(totals==5)),
                  at_least_four=int(sum(totals>=4)))
    for name, threshold in [("measured",0), ("eligible",.9)]:
        v = [s for s in scores.values() if s >= threshold]
        result[name] = dict(n=len(v), mean=mean(v), sd=stdev(v))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["panel","audit"])
    choice = parser.parse_args().dataset
    print(json.dumps(audit() if choice == "audit" else panel(), indent=2, allow_nan=False))
