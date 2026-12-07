# Generative AI for stakeholder management in projects

Repository of the code, notebooks, datasets, and saved results associated with the study of generative AI for stakeholder management in projects. It includes IBM Granite prompt tuning, LLaMA 4 with retrieval-augmented generation (RAG), and general model benchmarks.

## Repository map

| Path | Contents |
| --- | --- |
| `SmallScale_LLM/` | Granite prompt-tuning notebooks, deployment notebook, and training data. |
| `LargeScale_LLM/` | LLaMA 4 RAG notebook and Chroma database artifacts. |
| `GeneralBenchmark/` | Benchmark notebook and saved model result files. |
| `Evaluation_Tests/` | Statistical evaluation notebook and Q&A factuality evaluation script. |
| `Final Results/` | Consolidated evaluation workbooks. |
| `Benchmark_AUTOAI_Results/` | Benchmark result reports. |
| `Knowledge Base/` | Systematic literature review workbook. |

`SmallScale_LLM/chosen_prompt_tuning.ipynb` contains the adopted Granite prompt-tuning configuration. `SmallScale_LLM/prompt_tuning_test_1.ipynb` contains the first experiment.

## Q&A datasets

`SmallScale_LLM/TrainingData/qa_stakeholders_5550.json` is the prompt-tuning dataset. `SmallScale_LLM/TrainingData/qa_stakeholders_5550_avaliacao.jsonl` is the companion dataset for the factuality evaluation workflow. The DeepSeek generation notebook writes to `qa_stakeholder_generated.json`.

## Q&A factuality evaluation

The workflow scores each evaluation record with RAGAS `Faithfulness`, samples records with scores of at least `0.90`, and prepares blinded files for three independent reviewers. Each reviewer labels all five criteria below as `pass`, `fail`, or `uncertain`, adding a note for each `fail` or `uncertain` label.

| Criterion | Pass means |
| --- | --- |
| `source_page_verified` | The cited article and page are the source of the supplied context. |
| `question_answerable_from_context` | The context contains enough information to answer the question. |
| `all_material_claims_supported` | Each material factual claim in the response is supported by the context. |
| `no_contradiction` | The response does not reverse or contradict the source's meaning. |
| `question_response_aligned_and_complete` | The response answers the question and neither text is materially truncated or mismatched. |

A reviewer passes a pair only when all five criteria pass. A `fail` on any criterion makes that review a fail; otherwise an unresolved criterion makes it uncertain. The combined acceptance rule is a RAGAS Faithfulness score of at least `0.90` followed by `pass` on all five manual criteria from each of the three reviewers. Reviewer disagreement is sent for documented adjudication.

### Install

From the repository root, create and activate an environment and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in the local `.env` file. Never commit a real API key or include it in reviewer files.

### Run

Start with a 60-record stratified pilot:

```powershell
python Evaluation_Tests\qa_pair_eval_pipeline.py score --limit 60
```

Score the full dataset after the pilot:

```powershell
python Evaluation_Tests\qa_pair_eval_pipeline.py score --all --confirm-full-run
```

Prepare a stratified sample of up to 500 qualifying records for the three reviewers:

```powershell
python Evaluation_Tests\qa_pair_eval_pipeline.py prepare-review --threshold 0.90 --sample-size 500
```

Share `manual_review_validator_1.csv`, `_2.csv`, and `_3.csv` with the respective reviewers. After all three files are complete, aggregate the reviews:

```powershell
python Evaluation_Tests\qa_pair_eval_pipeline.py aggregate-review
```

Evaluation outputs are written to `Evaluation_Tests/qa_pair_eval_outputs/`. The scoring stage makes API calls; review preparation and aggregation operate on files.

## Project dependencies

Install the libraries used across the notebooks and evaluation workflow with `pip install -r requirements.txt`.

## Credentials

Keep API keys in a local `.env` file. The `.env` file is ignored by Git; `.env.example` contains the variable name without a real key.
