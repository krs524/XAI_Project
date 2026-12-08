# Evaluating Student Dropout Risk with Explainable AI: Simple but Faithful?

## 1. Project Overview

A dropout-risk prediction can flag students who may need support, but it does not explain why the model considers them at risk. This study examines whether simpler explanations can remain faithful to model behavior while retaining information relevant to academic advising, including for students with unusual profiles. Faithfulness is assessed against independently observed model responses, rather than inferred from predictive performance or agreement between explanation methods.

| Research element | Description |
| --- | --- |
| Data | UCI Predict Students' Dropout and Academic Success |
| Model | XGBoost binary classifier |
| Stakeholder | Academic advisors |
| Decision | Whether a student requires further discussion, investigation or support at the end of the first semester |
| Explanation principle | Simplicity (Lombrozo, 2007) |
| Explanation methods | TreeSHAP, LIME and DiCE |

This is a retrospective research study, not a deployed advising system. Potential usefulness is assessed without measuring improvements in advisor understanding or decision-making.

## 2. Research Question and Hypotheses

**Research question:** Can simple explanations of student dropout-risk predictions remain faithful to model behavior while providing potentially useful information for academic advisors making student-support decisions, even for students with unusual profiles?

- **H1 - Simplicity and faithfulness:** Explanations highlighting a few important features may retain substantial information about a prediction, although excessive simplification may obscure important model behavior.
- **H2 - Differences between explanation methods:** TreeSHAP, LIME and DiCE may differ in faithfulness, stability and potential usefulness because they explain different aspects of predictions.
- **H3 - Unusual profiles and robustness:** Explanations may be less faithful or stable for students with unusual profiles and may respond inconsistently to small changes in student characteristics.

The study assesses these hypotheses descriptively, without formal significance testing.

## 3. Dataset and Methodology

### Dataset

The [Predict Students' Dropout and Academic Success dataset](https://doi.org/10.24432/C5MC89) contains 4,424 student records and 36 predictors from a Portuguese higher education institution. The study excludes 794 students with an *Enrolled* outcome to define a binary classification task. Six second-semester predictors are also removed to reflect the intended end-of-first-semester advising point.

| Dataset characteristic | Count |
| --- | ---: |
| Students included | 3,630 |
| Predictors used | 30 |
| Dropout (class 1) | 1,421 |
| Graduate (class 0) | 2,209 |
| Training Data | 2,904 |
| Held-out test records | 726 |

A stratified 80:20 split (seed 42) separates the development and test sets. Nominal features are one-hot encoded, while binary, ordinal and quantitative features retain their numerical representations. Rare and unusual observations are kept. Preprocessing is fitted within each training fold and then on the full development set for final training.

### Predictive Models

Both XGBoost models use the same classifier configuration (200 trees, maximum depth of 3 and learning rate of 0.05) and five-fold stratified cross-validation splits. After training, they remain fixed throughout testing. Dropout is predicted when its probability exceeds 0.50.

- **Primary model:** Uses all 30 retained predictors. Simplicity concerns explanations, not the model's feature set.
- **Experimental model:** Adds a binary feature designed to match the outcome with probability 0.90. This deliberate target leakage tests whether explanations reveal learned shortcut reliance. The experimental model is not intended for deployment.

### Explanation Methods

| Method | Explanation and simplification |
| --- | --- |
| TreeSHAP | Attributes the predicted dropout probability relative to a fixed background reference, combining encoded contributions by original feature. |
| LIME | Approximates the model locally using a weighted linear surrogate fitted to generated samples. |
| DiCE | Searches for prediction-reversing profiles, subject to feature restrictions and independent validity checks. |

Primary-model TreeSHAP and LIME explanations are shortened to their top 10, 5 and 3 features without refitting. DiCE is evaluated using all accepted alternatives and the simplest among them, without assuming global minimality.

### Evaluation Framework

Before generating explanations, the study measures model responses to controlled individual and grouped feature changes. It uses dependency-aware replacements, compatible development records and Gower distance to construct and check modified profiles. Global tests cover 13 individual feature targets and one joint academic target across 726 held-out students.

Local tests attempt individual and dependency-aware grouped comparisons across the 30 original features for 60 students: 20 typical, 20 unusual and 20 difficult. Unusualness is identified using rare or unseen levels, joint contexts and distance from the nearest development record. Typical students are matched to unusual students; difficult cases include classification errors and near-threshold predictions.

NB05 brings the evaluation together in eight components:

| Component | Evaluation focus |
| --- | --- |
| D1 - Faithfulness | Compare TreeSHAP rankings with observed feature sensitivity, test LIME predictions and response directions on independently modified profiles, and assess DiCE reversal, acceptance and availability. |
| D2 - Simplicity | Measure information retention and fidelity as attribution explanations become shorter, and assess the number and size of counterfactual changes. |
| D3 - Agreement and disagreement | Compare rankings, feature overlap and signs, and examine six disagreement cases in detail. |
| D4 - Stability | Compare LIME and DiCE explanations across repeated runs (seeds 42–46). |
| D5 - Robustness | Compare explanations after shared, valid individual feature changes (three per student), distinguishing class-preserving from class-changing responses. |
| D6 - Planted shortcut | Test both shortcut values with other predictors fixed, then examine shortcut prominence, agreement with model responses and recovery of known shortcut-only reversals. |
| D7 - Potential stakeholder usefulness | Assess individualized information, information preservation and potential advising relevance, including three preselected student cases. |
| D8 - Synthesis | Domain alignment, hypothesis assessment, research findings and limitations. |

Nine educational studies inform five domain expectations (DE1-DE5), and seven stakeholder sources inform three requirements (SR1-SR3). These guide the assessment of educational alignment and potential advising usefulness, separately from technical faithfulness. Controlled comparisons reveal model responses, not causal effects or exact ground-truth attributions. Unavailable comparisons, failed attempts and rejected alternatives remain in the evaluation.

## 4. Repository Structure

```text
XAI_Project/
├── README.md
├── requirements.txt
├── docs/
│   ├── decision_log.md
│   └── faithfulness_test_plan.md
├── inputs/
│   └── nb05/
│       ├── integrated_feature_reference.csv
│       ├── disagreement_assessments.csv
│       └── stakeholder_case_assessments.csv
├── notebooks/
│   ├── _01_.ipynb
│   ├── _02_.ipynb
│   ├── _03_.ipynb
│   ├── _04_.ipynb
│   └── _05_.ipynb
└── results/
    ├── artifacts/
    │   ├── notebook_01_artifacts.zip
    │   ├── notebook_02_artifacts.zip
    │   ├── notebook_03_artifacts.zip
    │   ├── notebook_04_artifacts.zip
    │   └── notebook_05_artifacts.zip
    └── figures/
        ├── nb03/
        ├── nb04/
        └── nb05/
```

The `inputs/nb05/` folder holds the feature reference and researcher assessments used in NB05. The computational ZIPs contain the data, fitted pipelines, configurations, results and reusable Python modules. Figures are stored separately in PNG and PDF formats.

## 5. Notebook Workflow

Each output ZIP preserves earlier computational files and adds the current stage’s results. This cumulative structure allows separate runtimes without repeating completed work.

| Notebook | Responsibility | Required input | Output archive (file count) |
| --- | --- | --- | --- |
| [NB01 - Data](notebooks/_01_.ipynb) | Data audit, feature analysis, partitioning and shortcut construction | UCI dataset, retrieved automatically | [NB01 ZIP](results/artifacts/notebook_01_artifacts.zip) (7) |
| [NB02 - Model Building](notebooks/_02_.ipynb) | Preprocessing, cross-validation and final fitted pipelines | [NB01 ZIP](results/artifacts/notebook_01_artifacts.zip) | [NB02 ZIP](results/artifacts/notebook_02_artifacts.zip) (14) |
| [NB03 - Model Behavior](notebooks/_03_.ipynb) | Held-out predictions, controlled comparisons and student selection | [NB02 ZIP](results/artifacts/notebook_02_artifacts.zip) | [NB03 ZIP](results/artifacts/notebook_03_artifacts.zip) (29) |
| [NB04 - Explanation Methods](notebooks/_04_.ipynb) | Explanation generation and verification, repeated-seed and modified-profile runs | [NB03 ZIP](results/artifacts/notebook_03_artifacts.zip) | [NB04 ZIP](results/artifacts/notebook_04_artifacts.zip) (41) |
| [NB05 - Evaluation and Comparison](notebooks/_05_.ipynb) | D1–D8 evaluation, case assessments and research synthesis | [NB04 ZIP](results/artifacts/notebook_04_artifacts.zip) and [three CSVs](inputs/nb05/) | [NB05 ZIP](results/artifacts/notebook_05_artifacts.zip) (59) |

NB03, NB04 and NB05 also export six, six and ten figures, respectively, in separate figure ZIPs. For the final evaluation, the NB05 computational archive includes `evaluation_results.joblib`, `evaluation_table_index.csv`, `principal_results.csv`, `hypothesis_assessment.csv`, `domain_alignment.csv`, `failure_summary.csv` and detailed assessment records under `artifacts/evaluation/` inside the ZIP.

## 6. Software Requirements

The notebooks were developed in **Google Colab with Python 3.13.18**. All 15 reference package versions are listed in [requirements.txt](requirements.txt), including the core scientific computing, machine learning and explanation libraries. The `ucimlrepo` package is needed for NB01 dataset retrieval; the later stages reuse prepared data.

Follow each notebook's setup cells and check package versions, particularly before loading saved models. Install any missing or mismatched dependencies using the reference versions, and restart the runtime if needed. Internet access is required for package installation and NB01 data retrieval. A clean installation of all 15 packages together has not been independently tested.

## 7. Execution and Reproducibility

### Inspecting Existing Results

The notebooks on GitHub contain saved code, outputs, tables and interpretations. You can also browse the [exported figures](results/figures/) or download the [computational archives](results/artifacts/) without rerunning the experiments.

### Running Individual Notebooks

1. Download the notebook you want to run and its required input ZIP from Section 5. On GitHub, use **Download raw file** where available.
2. Open the downloaded notebook in [Google Colab](https://colab.research.google.com/) using **File > Upload notebook**, and start a fresh runtime.
3. Run the cells in order, including setup and validation. Upload the required ZIP when prompted; there is no need to extract it yourself. NB01 retrieves UCI dataset ID 697 and does not require a ZIP. Use only trusted project archives, as they contain serialized Python objects.
4. For NB05, supply the additional CSV inputs described below.
5. Complete the validation and export cells. Download the generated computational ZIP and, where applicable, the separate figure ZIP. Keep verification outputs separate from the published reference files.

For example, NB03 needs only the NB02 ZIP as its research input. NB05 uses saved model responses and explanations, reconstructing LIME surrogate outputs where needed. It does not retrain models, make new XGBoost predictions or regenerate explanations.

**NB05 input upload order:**

1. `notebook_04_artifacts.zip`
2. [integrated_feature_reference.csv](inputs/nb05/integrated_feature_reference.csv)
3. [disagreement_assessments.csv](inputs/nb05/disagreement_assessments.csv) **and** [stakeholder_case_assessments.csv](inputs/nb05/stakeholder_case_assessments.csv), selected together at the same upload prompt. Hold Ctrl on Windows (Command on macOS) to select nonadjacent files.

Keep the CSVs unchanged: NB05 checks the feature-reference fingerprint and whether the assessments match their supporting evidence.

Alternatively, NB05 can read all four inputs from one directory. Keep the expected filenames, set `NB05_INPUT_DIR` to that directory and use `NB05_OUTPUT_DIR` to change the output location. Local execution support for earlier notebooks is not established.

### Reproducing the Complete Pipeline

Run NB01 through NB05 in order, passing each new ZIP to the next notebook. Use fresh runtimes and keep compatible outputs together.

```text
UCI dataset → NB01 → NB02 → NB03 → NB04 → NB05
             Each stage passes its ZIP to the next.
                                         NB05 also uses three CSVs.
```

NB04 and NB05 record the actual input ZIP’s SHA-256 hash without requiring a fixed historical hash. Integrity, file layout and research settings are still checked. If regenerated evidence differs, review the qualitative assessments and written interpretations before reuse. Markdown cells do not update automatically.

### Reproducibility Verification

All five reference archives passed integrity checks and preserved the preceding stage's files byte-for-byte (7/7, 14/14, 29/29 and 41/41 at successive transfers). Each notebook was also rerun in a fresh Colab runtime using its published inputs, where applicable. The regenerated archives were compared with the reference outputs.

| Stage | Computational artifact comparison | Figure comparison |
| --- | --- | --- |
| NB01 | All 7 files byte-identical | Not applicable |
| NB02 | All 14 files byte-identical | Not applicable |
| NB03 | All 29 files byte-identical | All 6 figures matched |
| NB04 | 37 of 41 files byte-identical; the remaining 4 differ in runtime measurements only | All 6 figures matched |
| NB05 | 58 of 59 files byte-identical; the remaining JSON file differs only in key order | All 10 figures matched |

All 22 PNG figures were byte-identical. The corresponding PDFs matched in extracted text and rendered pixels at 200 DPI, although their binary contents differed. NB05 also reproduced the supporting evidence for the six disagreement and three stakeholder cases and verified the previously recorded assessments. Different ZIP fingerprints do not necessarily indicate changed results because archive metadata can vary between executions.

For NB04, the four differing files contain execution-time measurements. The two differing Parquet files were compared using their schemas and encoded column contents rather than fully decoded tables.

These comparisons support **stage-level reproducibility for all five notebooks**. They do not constitute a separate sequential end-to-end rerun using newly generated inputs at every stage. Fresh notebook cells and displayed outputs were not compared independently of the exported artifacts. The original reference outputs are retained.

## 8. Key Findings

| Held-out metric | Primary model | Experimental model |
| --- | ---: | ---: |
| ROC-AUC | 0.9549 | 0.9872 |
| Accuracy | 89.81% | 94.90% |
| F1-score | 0.8679 | 0.9363 |

The experimental model’s higher scores reflect deliberate target leakage, not better advising performance. Changing only the shortcut from 0 to 1 increased dropout probability by an average of 42.26 percentage points across the 726 held-out students, confirming learned reliance.

The following table summarizes the relationship between explanation size, information retention and faithfulness for the primary model.

| Primary-model baseline measure (student-level median) | Full (30) | Top 10 | Top 5 | Top 3 |
| --- | ---: | ---: | ---: | ---: |
| TreeSHAP absolute contribution magnitude retained | 100% | 91.57% | 76.80% | 65.95% |
| TreeSHAP observed individual sensitivity retained | 100% | 80.83% | 52.85% | 35.98% |
| LIME independent prediction MAE (pp) | 9.58 | 10.93 | 13.17 | 16.48 |
| LIME direction agreement on nonzero model responses | 74.46% | 35.71% | 21.05% | 13.04% |

*pp = percentage points; MAE = mean absolute error. Sensitivity retention includes only features with valid individual comparisons (100% for the full explanation by definition). LIME results are based on independent individual replacements.*

- **TreeSHAP:** Full explanations reconstructed all 60 primary-model predictions within numerical tolerance. The median Spearman correlation with observed feature sensitivity was 0.7481. Moderate simplification retained substantial information, but contribution retention exceeded sensitivity retention at every reduced size. Accurate reconstruction alone does not establish faithfulness.
- **LIME:** Shorter explanations selected more consistent feature sets across seeds but agreed less often with the direction of nonzero model responses. Prediction-change MAE decreased despite this decline in directional agreement. Across 540 runs, all 2,699,460 generated non-anchor sample instances failed at least one absolute and one relative consistency check. The neighborhoods were retained without filtering or repair.
- **DiCE:** All 510 distinct primary-model baseline alternatives reversed the prediction, but only 205 (40.20%) passed every acceptance check. Accepted alternatives involved one or two feature changes and were available for 35 of 60 students. Nine queries were unsupported, and the other 16 unsuccessful queries returned no accepted alternative.
- **Agreement and unusual profiles:** Full TreeSHAP and LIME rankings had a median Spearman correlation of 0.508. Disagreement alone does not establish which method is more faithful. Accepted counterfactuals were available for 5 of 20 unusual, 11 of 20 typical and 19 of 20 difficult students. TreeSHAP retained less sensitivity for unusual profiles, but LIME did not consistently perform worse. Nine of 180 shared robustness modifications changed the predicted class, so explanation changes must be considered alongside model responses.
- **Constructed shortcut:** In the experimental baseline, TreeSHAP ranked the shortcut among the top three for 58 of 60 students; LIME ranked it first for all 60. DiCE found none of the 31 known shortcut-only reversals, including the 27 supported queries. Feature prominence alone does not guarantee an accurate account of model reliance.
- **Domain and stakeholder evidence:** Observed primary-model behavior was consistent with four of the five domain expectations; the additional predictive role of prior academic preparation remained inconclusive. Academic progression and financial responses generally aligned with the corresponding expectations, but explanations did not always capture them faithfully. Shorter explanations sometimes omitted related information needed for interpretation. Of 92 individual feature changes in accepted Dropout-to-Graduate counterfactuals, only four were judged potentially actionable by the researcher. These are not proven interventions.

**Hypothesis assessment:** H1 and H2 were supported descriptively, while H3 was partially supported. Simpler explanations can preserve important predictive information, but their potential usefulness for advising depends on the method, explanation size, student profile and context needed for the decision. No method or explanation size performed best across all evaluation dimensions.

## 9. Limitations

The study uses one retrospective dataset, a fixed model configuration across two conditions and a local sample selected for comparison rather than representativeness. Exact availability of every predictor at the intended advising point, probability calibration and prospective advising performance remain unverified. Observed sensitivity depends on the replacement strategy and available compatible records. Results also depend on the explanation settings, including TreeSHAP's background, LIME's generated neighborhoods and DiCE's search and validity restrictions.

Feature count measures explanation size, not human understanding. Stakeholder assessments draw on literature and researcher judgments, without direct advisor evaluation. Prediction reversal and record consistency do not establish causal effects, intervention feasibility or practical benefit. The models are intended for research, not autonomous student-support decisions.

## 10. Supporting Documentation

| Material | Purpose |
| --- | --- |
| [Decision log](docs/decision_log.md) | Research decisions, rationale and methodological refinements |
| [Faithfulness test plan](docs/faithfulness_test_plan.md) | Planned tests and interpretation criteria |
| [Computational artifacts](results/artifacts/) | Saved inputs and outputs for all five stages |
| Research figures: [NB03](results/figures/nb03/), [NB04](results/figures/nb04/), [NB05](results/figures/nb05/) | Visual evidence from model-behavior and explanation evaluations |

## 11. References and Acknowledgments

The references below cover the dataset, explanation principle and main methods. The accompanying research report discusses the educational and stakeholder literature in more detail.

- Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict students' dropout and academic success* [Data set]. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5MC89)
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. [DOI](https://doi.org/10.1145/2939672.2939785)
- Lombrozo, T. (2007). Simplicity and probability in causal explanation. [DOI](https://doi.org/10.1016/j.cogpsych.2006.09.006)
- Gower, J. C. (1971). A general coefficient of similarity and some of its properties. [DOI](https://doi.org/10.2307/2528823)
- Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. [DOI](https://doi.org/10.1038/s42256-019-0138-9)
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why should I trust you?”: Explaining the predictions of any classifier. [DOI](https://doi.org/10.1145/2939672.2939778)
- Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. [DOI](https://doi.org/10.1145/3351095.3372850)

The study uses the publicly available UCI dataset and the open-source scientific computing and explanation libraries documented in `requirements.txt`.

