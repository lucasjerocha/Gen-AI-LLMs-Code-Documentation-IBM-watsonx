# Generative AI for stakeholder management in projects

This repository contains the data, notebooks and analysis materials for a design science study of two domain-adapted language model configurations for project stakeholder management. The workflow can be applied in another project context by replacing the source literature, case scenarios and connected IBM watsonx assets.

## Research workflow

1. **Build the domain corpus.** Use the systematic literature review workbook in `Knowledge Base/SLR_PRISMA_ARTICLES.xlsx` to identify the eligible papers. Place the 170 source PDFs in a local directory and set `SLR_PDF_DIR` to that directory. The PDFs are not included in this repository.

2. **Prepare the synthetic Q&A set.** Run `SmallScale_LLM/TrainingData/QandA_generation_DeepSeek.ipynb` to create stakeholder-management question and answer pairs from the literature. The notebook uses DeepSeek R1 Distill 70B through watsonx and writes `qa_pairs_stakeholder_generated.json`. `qa_stakeholders_5550.json` is the candidate set. The 5,000-pair tuning input is `qa_stakeholders_5000.json`.

3. **Adapt the small model.** Upload the 5,000-pair JSON file as a watsonx data asset, set `WATSONX_TRAINING_ASSET_ID`, and run `SmallScale_LLM/chosen_prompt_tuning.ipynb`. The notebook configures Granite 13B Instruct prompt tuning with seven epochs and a learning rate of 0.0001. `prompt_tuning_test_1.ipynb` contains the earlier experiment.

4. **Build the large RAG model.** Run `LargeScale_LLM/ragLlama.ipynb` with the literature PDF directory and IBM watsonx credentials. It splits text into 1,024-character chunks with 256-character overlap, embeds them with `intfloat/multilingual-e5-large`, retrieves five passages per question and calls LLaMA 4 Maverick 17B.

5. **Apply the models to a new project.** Replace the 14 case prompts and practitioner responses in `Final Results/Results_Models+Humans.xlsx` with scenarios from the new project. The Granite and LLaMA inference notebooks read their questions from that workbook and use the shared prompt in `Final Results/system_prompt.txt`. The notebooks save generated responses in `Final Results/`.

6. **Conduct expert assessment.** Anonymize and randomize the practitioner and model responses, then have the expert panel score each response on the five dimensions in the manuscript. The rating workbook and panel analysis files are in `Final Results/` and `Evaluation_Tests/`. The manuscript's repeated-measures analysis was run in SPSS v27. The repository also includes offline descriptive, Friedman, Kruskal–Wallis and weighted-value calculations.

## Environment setup

From the repository root, create an environment and install the listed packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set the IBM watsonx URL, API key, project ID, space ID and model or data asset IDs used by the selected notebooks in the local `.env` file. Set `SLR_PDF_DIR` to the local directory containing the 170 source PDFs. Model access and API usage may incur charges.

## Q&A evaluation materials

`SmallScale_LLM/TrainingData/qa_stakeholders_5550_avaliacao.jsonl` contains the 5,550 question, answer and context records used by the RAGAS workflow. `Evaluation_Tests/qa_pair_eval_pipeline.py` scores records with RAGAS Faithfulness and can prepare and aggregate blinded two-reviewer files. Set `OPENAI_API_KEY` for its scoring stage. Run `python Evaluation_Tests/qa_pair_eval_pipeline.py --help` to view the commands.

`Evaluation_Tests/qa_pair_eval_outputs/manual_audit_500_pairs.xlsx` contains the completed five-criterion manual audit. `Evaluation_Tests/study.py audit` summarizes that audit together with the measured RAGAS scores. `Evaluation_Tests/study.py panel` summarizes the expert rating workbook.

## Repository map

| Path | Contents |
| --- | --- |
| `SmallScale_LLM/` | Granite prompt tuning, inference and Q&A generation notebooks. |
| `LargeScale_LLM/` | LLaMA 4 RAG notebook and Chroma artifacts. |
| `GeneralBenchmark/` | General model benchmark notebook and saved results. |
| `Evaluation_Tests/` | Q&A evaluation workflow, audit data and offline analysis. |
| `Final Results/` | Scenario responses, expert ratings and shared prompt. |
| `Knowledge Base/` | Systematic literature review workbook. |
| `Benchmark_AUTOAI_Results/` | Saved model benchmark reports. |

Keep credentials in a local `.env` file. The file is ignored by Git.
