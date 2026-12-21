"""RAGAS-first evaluation and blinded two-reviewer workflow for Q&A pairs.

Stages
------
1. score: score each record's response against its supplied retrieved_contexts
   with RAGAS Faithfulness. A small stratified run is the default; scoring the
   full input requires the explicit --all --confirm-full-run flags.
2. prepare-review: stratified-random sample from RAGAS-passing records and write
   two separate, score-blinded CSV files (one per human reviewer).
3. aggregate-review: combine the completed reviewer files. Unanimous decisions
   are summarized; any disagreement is flagged for adjudication.

This script does not generate or change training data, and it never prints the
API key. Keep the key in an ignored .env file or an environment variable.
"""

# Repository maintenance refresh: 2026-12-21

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    REPO_ROOT
    / "SmallScale_LLM"
    / "TrainingData"
    / "qa_stakeholders_5550_avaliacao.jsonl"
)
DEFAULT_OUTPUT = REPO_ROOT / "Evaluation_Tests" / "runs" / "qa"
RUBRIC_FIELDS = (
    "source_page_verified",
    "question_answerable_from_context",
    "all_material_claims_supported",
    "no_contradiction",
    "question_response_aligned_and_complete",
)
VALID_LABELS = {"pass", "fail", "uncertain"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL inválido na linha {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"A linha {line_number} não contém um objeto JSON.")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_id(row: dict[str, Any]) -> str:
    value = row.get("record")
    if value is None or str(value).strip() == "":
        raise ValueError("Todo registro precisa de um campo 'record' não vazio.")
    return str(value)


def input_fingerprint(row: dict[str, Any]) -> str:
    """Prevent reusing a score if a record's question, answer, or context changes."""
    payload = {
        "user_input": row.get("user_input"),
        "response": row.get("response"),
        "retrieved_contexts": row.get("retrieved_contexts"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_input(rows: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    required = ("user_input", "response", "retrieved_contexts")
    for row in rows:
        rid = record_id(row)
        if rid in seen:
            raise ValueError(f"ID de registro duplicado no arquivo: {rid}")
        seen.add(rid)
        missing = [field for field in required if field not in row]
        if missing:
            raise ValueError(f"Registro {rid} sem campos obrigatórios: {missing}")
        if not isinstance(row["retrieved_contexts"], list):
            raise ValueError(f"retrieved_contexts deve ser uma lista (registro {rid}).")


def proportional_sample(
    rows: list[dict[str, Any]], sample_size: int, seed: int
) -> list[dict[str, Any]]:
    """Sample proportionally by dataset_group using largest-remainder allocation."""
    if sample_size >= len(rows):
        return list(rows)
    if sample_size < 1:
        raise ValueError("O tamanho da amostra precisa ser maior que zero.")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("dataset_group") or "unspecified")].append(row)

    exact = {name: sample_size * len(group) / len(rows) for name, group in groups.items()}
    allocation = {name: math.floor(value) for name, value in exact.items()}
    remainder = sample_size - sum(allocation.values())
    order = sorted(groups, key=lambda name: (exact[name] - allocation[name], name), reverse=True)
    for name in order[:remainder]:
        allocation[name] += 1

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for name in sorted(groups):
        group = groups[name]
        rng.shuffle(group)
        selected.extend(group[: allocation[name]])
    rng.shuffle(selected)
    return selected


async def score_rows(args: argparse.Namespace) -> None:
    # Import only for the score stage, so review preparation/aggregation can run
    # without an API key or RAGAS installed.
    try:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness
    except ImportError as exc:
        raise SystemExit(
            "Dependências ausentes. Instale requirements.txt antes da etapa score."
        ) from exc

    load_dotenv(REPO_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY não encontrado. Configure-o no .env local; não cole a chave no script."
        )

    input_rows = read_jsonl(args.input)
    validate_input(input_rows)
    if args.all:
        if not args.confirm_full_run:
            raise SystemExit(
                "A avaliação completa pode gerar cobrança. Repita com --all --confirm-full-run."
            )
        rows_to_score = input_rows
    else:
        rows_to_score = proportional_sample(input_rows, args.limit, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "ragas_scores.jsonl"
    completed: dict[str, dict[str, Any]] = {}
    if checkpoint.exists():
        for result in read_jsonl(checkpoint):
            if result.get("model") != args.model or result.get("evaluation_source") != "ragas_actual":
                raise SystemExit("Checkpoint incompatível. Escolha outro --output-dir.")
            if result.get("status") == "scored":
                completed[str(result["record"])] = result

    pending = [
        row
        for row in rows_to_score
        if record_id(row) not in completed
        or completed[record_id(row)].get("input_fingerprint") != input_fingerprint(row)
    ]
    if not pending:
        print("Todos os registros solicitados já têm score RAGAS no checkpoint.")
        return

    client = AsyncOpenAI(timeout=args.timeout, max_retries=3)
    llm = llm_factory(args.model, client=client)
    metric = Faithfulness(llm=llm)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def score_one(row: dict[str, Any]) -> dict[str, Any]:
        rid = record_id(row)
        contexts = [str(c).strip() for c in row["retrieved_contexts"] if str(c).strip()]
        base = {
            "model": args.model,
            "evaluation_source": "ragas_actual",
            "record": rid,
            "dataset_group": row.get("dataset_group"),
            "source_pdf": row.get("source_pdf"),
            "source_doi": row.get("source_doi"),
            "input_fingerprint": input_fingerprint(row),
            "faithfulness": None,
        }
        if not contexts:
            return {**base, "status": "missing_context", "error_type": None}
        async with semaphore:
            try:
                result = await metric.ascore(
                    user_input=str(row["user_input"]),
                    response=str(row["response"]),
                    retrieved_contexts=contexts,
                )
                value = float(result.value)
                if not 0 <= value <= 1:
                    raise ValueError("Invalid Faithfulness score")
                return {**base, "faithfulness": value, "status": "scored", "error_type": None}
            except Exception as exc:  # Save the failure class, never credentials/request data.
                return {
                    **base,
                    "status": "error",
                    "error_type": type(exc).__name__,
                }

    try:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            results = await asyncio.gather(*(score_one(row) for row in batch))
            write_jsonl(checkpoint, results, append=True)
            done = min(start + len(batch), len(pending))
            print(f"Salvos {done}/{len(pending)} registros pendentes.")
    finally:
        await client.close()

    all_scores = read_jsonl(checkpoint)
    # Keep the most recent result for each ID; failed records are retryable.
    by_id: dict[str, dict[str, Any]] = {}
    for result in all_scores:
        by_id[str(result["record"])] = result
    write_jsonl(checkpoint, list(by_id.values()))
    print(f"Scores gravados em: {checkpoint}")


def prepare_review(args: argparse.Namespace) -> None:
    source_rows = read_jsonl(args.input)
    validate_input(source_rows)
    scores = read_jsonl(args.scores)
    if any(s.get("evaluation_source") != "ragas_actual" or not s.get("model") for s in scores):
        raise SystemExit("Use um arquivo de uma execução identificada por modelo.")
    if len({s["model"] for s in scores}) != 1:
        raise SystemExit("Use os resultados de um único modelo.")
    score_rows_by_id = {record_id(row): row for row in scores}

    candidates = [
        row
        for row in source_rows
        if (score := score_rows_by_id.get(record_id(row)))
        and score.get("input_fingerprint") == input_fingerprint(row)
        and score.get("status") == "scored"
        and isinstance(score.get("faithfulness"), (float, int))
        and args.threshold <= float(score["faithfulness"]) <= 1
    ]
    if not candidates:
        raise SystemExit("Nenhum registro atingiu o limiar RAGAS informado.")

    sample = proportional_sample(candidates, min(args.sample_size, len(candidates)), args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_fields = [
        "record",
        "dataset_group",
        "source_pdf",
        "source_title",
        "source_doi",
        "source_url",
        "pdf_page",
        "user_input",
        "response",
        "retrieved_contexts",
        *RUBRIC_FIELDS,
        "notes",
    ]

    for reviewer_number in range(1, args.reviewers + 1):
        reviewer_rows = list(sample)
        random.Random(args.seed + reviewer_number).shuffle(reviewer_rows)
        output_path = args.output_dir / f"manual_review_validator_{reviewer_number}.csv"
        if output_path.exists() and not args.force:
            raise SystemExit(
                f"O arquivo já existe: {output_path}. Use --force para substituí-lo."
            )
        with output_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=output_fields, extrasaction="ignore")
            writer.writeheader()
            for row in reviewer_rows:
                output = {key: row.get(key, "") for key in output_fields}
                output["retrieved_contexts"] = "\n\n--- CONTEXTO ---\n\n".join(
                    str(context) for context in row.get("retrieved_contexts", [])
                )
                for field in RUBRIC_FIELDS:
                    output[field] = ""
                output["notes"] = ""
                writer.writerow(output)

    sample_manifest = [
        {
            "record": record_id(row),
            "dataset_group": row.get("dataset_group"),
            "faithfulness": float(score_rows_by_id[record_id(row)]["faithfulness"]),
            "input_fingerprint": input_fingerprint(row),
        }
        for row in sample
    ]
    write_jsonl(args.output_dir / "manual_review_sample_manifest.jsonl", sample_manifest)
    print(
        f"Amostra: {len(sample)} de {len(candidates)} aprovados pelo RAGAS; "
        f"arquivos cegos para {args.reviewers} avaliadores em {args.output_dir}"
    )


def reviewer_decision(row: dict[str, str]) -> str:
    labels = [str(row.get(field, "")).strip().lower() for field in RUBRIC_FIELDS]
    if any(label not in VALID_LABELS for label in labels):
        return "incomplete"
    if all(label == "pass" for label in labels):
        return "pass"
    if "fail" in labels:
        return "fail"
    return "uncertain"


def aggregate_reviews(args: argparse.Namespace) -> None:
    reviewer_maps: list[dict[str, dict[str, str]]] = []
    for reviewer_number in range(1, args.reviewers + 1):
        path = args.review_dir / f"manual_review_validator_{reviewer_number}.csv"
        if not path.exists():
            raise SystemExit(f"Arquivo de revisão não encontrado: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        mapping = {str(row["record"]): row for row in rows}
        if len(mapping) != len(rows):
            raise SystemExit(f"IDs de registro duplicados no arquivo: {path}")
        reviewer_maps.append(mapping)

    expected_ids = set(reviewer_maps[0])
    if any(set(mapping) != expected_ids for mapping in reviewer_maps[1:]):
        raise SystemExit("Os arquivos dos avaliadores não contêm os mesmos IDs de amostra.")

    output_path = args.review_dir / "manual_review_consensus.csv"
    adjudication_path = args.review_dir / "manual_review_adjudication.csv"
    fields = ["record", "dataset_group", "reviewer_1", "reviewer_2", "consensus"]
    all_agree = 0
    counts: Counter[str] = Counter()
    adjudication_rows: list[dict[str, str]] = []
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rid in sorted(expected_ids, key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value)):
            decisions = [reviewer_decision(mapping[rid]) for mapping in reviewer_maps]
            if "incomplete" in decisions:
                consensus = "incomplete_review"
            elif len(set(decisions)) == 1:
                consensus = decisions[0]
                all_agree += 1
            else:
                consensus = "adjudication_required"
            counts[consensus] += 1
            output_row = {
                "record": rid,
                "dataset_group": reviewer_maps[0][rid].get("dataset_group", ""),
                "reviewer_1": decisions[0],
                "reviewer_2": decisions[1],
                "consensus": consensus,
            }
            writer.writerow(output_row)
            if consensus == "adjudication_required":
                adjudication_rows.append(
                    {
                        **output_row,
                        "adjudicator_decision": "",
                        "adjudicator_notes": "",
                    }
                )
    with adjudication_path.open("w", encoding="utf-8-sig", newline="") as f:
        adjudication_fields = [*fields, "adjudicator_decision", "adjudicator_notes"]
        writer = csv.DictWriter(f, fieldnames=adjudication_fields)
        writer.writeheader()
        writer.writerows(adjudication_rows)
    print(f"Consenso salvo em: {output_path}")
    print(f"Divergências para adjudicação: {adjudication_path}")
    print(f"Acordo exato entre os dois avaliadores: {all_agree}/{len(expected_ids)}")
    print("Resultados: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score", help="Score with RAGAS Faithfulness")
    score.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    score.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    score.add_argument("--model", default="gpt-5.4-mini")
    score.add_argument("--limit", type=int, default=60, help="Stratified pilot limit")
    score.add_argument("--all", action="store_true", help="Score every input record")
    score.add_argument("--confirm-full-run", action="store_true")
    score.add_argument("--seed", type=int, default=20261205)
    score.add_argument("--concurrency", type=int, default=2)
    score.add_argument("--batch-size", type=int, default=10)
    score.add_argument("--timeout", type=float, default=90.0)

    sample = subparsers.add_parser("prepare-review", help="Sample RAGAS-approved records")
    sample.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    sample.add_argument("--scores", type=Path, default=DEFAULT_OUTPUT / "ragas_scores.jsonl")
    sample.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    sample.add_argument("--threshold", type=float, default=0.90)
    sample.add_argument("--sample-size", type=int, default=500)
    sample.add_argument("--reviewers", type=int, default=2, choices=[2])
    sample.add_argument("--seed", type=int, default=20261205)
    sample.add_argument("--force", action="store_true")

    aggregate = subparsers.add_parser("aggregate-review", help="Summarize two independent reviews")
    aggregate.add_argument("--review-dir", type=Path, default=DEFAULT_OUTPUT)
    aggregate.add_argument("--reviewers", type=int, default=2, choices=[2])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "score":
        if args.limit < 1 or args.concurrency < 1 or args.batch_size < 1:
            raise SystemExit("limit, concurrency e batch-size devem ser maiores que zero.")
        asyncio.run(score_rows(args))
    elif args.command == "prepare-review":
        if not 0.0 <= args.threshold <= 1.0:
            raise SystemExit("threshold precisa estar entre 0 e 1.")
        prepare_review(args)
    elif args.command == "aggregate-review":
        aggregate_reviews(args)


if __name__ == "__main__":
    main()
