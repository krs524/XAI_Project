# Evaluating Student Dropout Risk with Explainable AI: Simple but Faithful?

## Faithfulness Test Plan

### 1. Research Objective and Hypotheses

Following Lombrozo’s (2007) simplicity principle, I will examine how reducing the number of features presented or changed in an explanation affects its faithfulness and potential usefulness. The primary stakeholder is an academic advisor deciding whether a student needs further discussion, investigation or support at the end of the first semester.

**Research question:** Can simple explanations of student dropout-risk predictions remain faithful to model behavior while providing potentially useful information for academic advisors making student-support decisions, even for students with unusual profiles?

- **H1 - Simplicity and faithfulness:** Explanations highlighting a few important features may retain substantial information about a prediction, although excessive simplification may obscure important model behavior.
- **H2 - Differences between explanation methods:** TreeSHAP, LIME and DiCE may differ in faithfulness, stability and potential usefulness because they explain different aspects of predictions.
- **H3 - Unusual profiles and robustness:** Explanations may be less faithful or stable for students with unusual profiles and may respond inconsistently to small changes in student characteristics.

The study will use the prepared UCI Predict Students' Dropout and Academic Success dataset, comprising 3,630 students with recorded Dropout or Graduate outcomes and 30 predictors. Second-semester academic measures have been excluded to reflect the intended end-of-first-semester advising point. A stratified 80:20 split (seed 42) separates 2,904 development records from 726 held-out test records. The development data will provide reference data and replacement values, while the held-out data will be used for evaluation.

The primary XGBoost model uses all 30 predictors, while a separate experimental model includes an additional artificial binary shortcut for controlled faithfulness testing. Both models follow the same training configuration and five-fold stratified cross-validation procedure. The final fitted models and their preprocessing pipelines will remain fixed throughout the investigation. Dropout (class 1) will be predicted when its probability exceeds 0.50, and Graduate (class 0) otherwise.

### 2. Domain and Stakeholder Expectations

Based on a review of nine educational studies, the following expectations will guide the assessment of model behavior and explanations:

- **DE1:** Stronger academic progression generally corresponds to lower dropout risk when academic workloads and circumstances are comparable.
- **DE2:** Previous educational preparation and admission circumstances may provide information beyond current academic performance.
- **DE3:** Financial difficulties may accompany greater dropout risk, while financial assistance may support persistence.
- **DE4:** Personal, family, institutional and economic characteristics may provide contextual information without a universal direction of association.
- **DE5:** Related characteristics may carry distinct or overlapping information, and their relevance may vary across students and circumstances.

These expectations describe what the model should reasonably learn without prescribing exact feature rankings or attribution values. To establish what explanations should communicate for academic advising, seven published research and practitioner-based sources inform three requirements:

- **SR1 - Meaningful individualized information:** Communicate relevant student characteristics, their recorded values and their contributions to the prediction or the effects of hypothetical changes, where appropriate.
- **SR2 - Simplicity and information preservation:** Present fewer features where possible while preserving important information about the prediction.
- **SR3 - Potential decision relevance:** Provide information that could reasonably help an advisor identify circumstances requiring further discussion, investigation or support.

An integrated literature mapping of the 30 features will support the assessment. Since the study does not involve direct advisor participation, the tests will assess potential usefulness of explanations for academic advising rather than their actual impact on advisors' understanding or decisions.

### 3. Model-Behavior Tests

I will make controlled changes to student features, guided by the educational literature, to examine whether the primary model has learned relationships consistent with domain expectations. The observed model responses will also serve as a basis for assessing the faithfulness of all three explanation methods.

Global tests will examine how the primary model responds to changes in relevant features across the held-out dataset, while local tests will examine its behavior for selected individual students. The experimental model will be tested separately to determine how strongly it relies on the artificial shortcut.

Each test will begin with the original student profile. Only the selected feature or group of related features will be modified, while all other features will remain unchanged.

#### 3.1 Global Level Tests

The following 13 individual feature targets and one joint academic target will be tested across all 726 held-out students.

| Feature or joint target | Planned change | Required context |
| --- | --- | --- |
| Approved units | 2-3 fewer or more; fallback 1 | Same course and enrolled workload |
| Semester grade | 2-3 points lower or higher; fallback 1 to less than 2 | Same course and enrolled workload |
| Approved units and semester grade jointly | Both in the same direction, using the above magnitudes and fallbacks | Same donor, course and enrolled workload |
| Previous qualification grade | 9-11 points lower or higher | Same previous qualification |
| Admission grade | 9-11 points lower or higher | Same course |
| Tuition fees up to date, debtor, scholarship holder | Toggle each binary feature separately | Supported financial combination |
| Enrolled units | 1-2 fewer or more | Same course |
| Units without evaluations | 1-2 fewer or more | Same course and enrolled workload |
| Evaluations | 2-4 fewer or more | Same course and enrolled workload |
| Credited units | 1-3 fewer or more | Same course and enrolled workload |
| Age at enrollment | 7-9 years lower or higher | Compatible application mode |
| Mother’s qualification | Up to two distinct observed alternatives | Applicable consistency checks |

The targets cover academic progression, prior preparation, financial indicators and personal or family context; credited units are exploratory. Select one eligible replacement per numerical direction, up to two distinct nominal alternatives or one binary toggle. For the joint academic test, first seek a donor meeting both preferred magnitudes, then the nearest donor within the permitted fallback combinations. When approved units cross zero, the grade magnitude may be relaxed for this joint test only. Matched individual comparisons will use exactly the same replacement values as the joint comparison, where valid.

#### 3.2 Replacement selection and validity

Where a donor is required, select the nearest compatible development student using equal-weight Gower distance over unchanged, nonconstant features. Numerical and ordinal distances use absolute differences divided by the development range, capped at one; nominal and binary distances use zero for a match and one otherwise. Ties are resolved by smallest donor ID. Neither outcomes, predictions nor explanations may influence donor selection. Use the preferred magnitudes before permitted fallbacks. Record the comparison as unavailable if no eligible replacement exists.

Data analysis and a review of the dataset's feature definitions helped identify relationships and dependencies between student features. These will guide the controlled modifications to ensure that changes remain consistent with the meaning of the features and the patterns observed in the development data.

Modified values must respect the applicable feature types, observed categories, ranges and dependencies. Academic counts must be nonnegative integers, and approved, credited and unevaluated units must not exceed enrolled units. Zero approved units require a zero semester grade, and vice versa, while zero enrollment requires all other academic measures to be zero. Based on the observed data, neither evaluation counts nor the sum of approved and unevaluated units will be constrained by enrolled units.

Modifications must also respect observed combinations of nationality and international status, course and attendance mode, economic indicators, and supported course and enrollment contexts. Application mode 39 requires an age at enrollment of at least 24. Financial indicators may be modified independently because all eight possible combinations are observed in the development data.

Any modification that introduces a new violation or fails an applicable dependency check will be rejected. Existing violations and unknown category mappings unrelated to the modification will be retained and flagged. If a modification affects a dependency involving an unknown category, the resulting combination must be supported by the development data. 

These checks will help maintain consistency in the modified student profiles without assuming that every valid modification is feasible in practice.

#### 3.3 Local student selection

For the local tests, I will select up to 60 distinct students from the held-out dataset across three categories, in the following order: unusual, typical and difficult. The selection will be based on student characteristics and baseline predictions from the trained primary model. To ensure reproducibility, candidate students will be sorted by ID, and a single random generator with seed 42 will be used for sampling without replacement. Actual student outcomes may be used where prediction correctness is part of the selection criteria, but neither controlled model responses nor explanations will influence the selection.

| Category | Planned selection |
| --- | --- |
| Unusual (20) | 10 with unseen discrete levels; 5 with unusually large nearest-development distances; 5 with rare levels or rare/unseen joint contexts. |
| Typical (20) | Students without unusualness flags, matched to unusual students by predicted class, correctness and predicted probability. |
| Difficult (20) | 7 false negatives, 7 false positives, 3 correctly predicted Dropout cases with probability above 0.50 and at most 0.60, and 3 correctly predicted Graduate cases with probability from 0.40 to 0.50. |

Unusualness checks cover 18 discrete features and five joint contexts: nationality/international status, course/attendance, debtor/tuition/scholarship, unemployment/inflation/GDP and course/zero-or-nonzero enrollment. Rare means one to four development occurrences and unseen means none. A profile is unusually distant if its nearest-development Gower distance exceeds the 95th percentile of development leave-one-out nearest-neighbor distances. For this check, use all nonconstant original features.

Match unusual students to unused typical students in four passes: same predicted class and correctness, same class, same correctness, then any eligible typical student. Within each pass, prefer the closest predicted probability, then smallest ID. Redistribute shortages only within the same category in the predefined priority order. If the unusual quota remains short, randomly fill the remaining typical quota with eligible unmatched students; exclude these from paired comparisons. Preserve all flags, match quality and shortfalls. The sample is diagnostic rather than representative.

Before generating explanations, preselect one student per available category for the detailed advising assessment using a separate seed-42 generator, sorted IDs and the order typical, unusual, difficult. Do not replace these students after explanation failure.

#### 3.4 Local controlled changes

For each selected student, attempt changes across all 30 features, reusing eligible global individual comparisons. For the remaining features, seek up to two distinct alternatives for nominal features, changes of one position in either direction for application order within the same course, and one toggle for each binary feature. Dependent binary features require compatible replacements. Economic indicators use observed lower and higher values. Course replacements require the same enrolled workload and supported attendance and enrollment context. Previous qualification replacements must preserve a grade within the observed range for the replacement qualification.

Individual replacements take priority. If unavailable, attempt a grouped replacement within the planned slot limit for these four dependency groups:

- Approved units and semester grade.
- Nationality and international status.
- Course and attendance mode.
- Unemployment rate, inflation rate and GDP.

Use compatible values from the same donor, preserving the target’s direction or alternative, magnitude where applicable, and required context. For approved-unit/grade fallbacks, reuse the dedicated joint comparison if it meets the target requirements; otherwise seek a compatible joint replacement. The joint zero-crossing exception cannot relax a local grade target. Record actual changed features and keep grouped responses separate from individual responses.

Each student has 52 planned local comparison slots (23 reused global individual slots and 29 additional slots). Record each as individual, grouped fallback or unavailable, including failed grouped attempts. Reused valid profiles satisfy their corresponding slots, but identical profiles need only be evaluated once. Keep dedicated joint and matched academic comparisons separately identified.

#### 3.5 Constructed shortcut test

The artificial binary feature is designed to agree with the target with probability 0.90. Development values remain fixed (seed 123); generate held-out values once (seed 124) and record their realized agreement. This intentional target leakage is for testing only, not advising.

For all 726 held-out students, evaluate both shortcut values (0 and 1) with every other feature fixed. Record the probability difference and any class reversal. Reuse these paired predictions as the independent reference for the selected students’ experimental-model explanations. The construction alone does not establish learned reliance or an exact attribution value.

### 4. Planned Explanation Experiments

Generate TreeSHAP, LIME and DiCE explanations for the same selected students under both model conditions. Use the primary model for the full evaluation, including whether its learned relationships align with domain expectations. Use the experimental model specifically to examine its reliance on the artificial shortcut and whether the explanation methods faithfully reveal this reliance. Baseline stochastic runs will use seed 42.

**TreeSHAP:** Use exact interventional TreeSHAP on the dropout-probability scale with 100 fixed development background records sampled without replacement (seed 42, same IDs across models and runs). Sum signed encoded contributions by original feature. Verify that the reference probability plus the contributions reconstructs the model probability within 10⁻⁶. Additivity is a technical check, not an independent faithfulness test; interventional assumptions may break dependencies.

**LIME:** Fit a local linear surrogate for dropout probability using all development records as reference data, 5,000 samples per run (including the original profile), quartile discretization, all features, Ridge regression (alpha 1), Euclidean distance and the default kernel and width. Treat nominal and binary features and application order categorically. Inspect the 4,999 non-anchor samples for absolute and newly introduced or affected unresolved consistency violations without filtering or repair. Retain the fitted intercept, signed coefficients and exact feature transformations for independent evaluation. Check that the saved surrogate can be reconstructed; do not refit it or clip its outputs.

**DiCE:** Use standard Random Search, requesting ten opposite-class alternatives per run with 5,000 candidate samples per search stage and no post-hoc sparsity adjustment. Permit changes to the six academic measures, debtor, tuition status, scholarship, course, attendance mode and displaced status (12 features); fix the remaining 18. The experimental model also permits the shortcut. Changed categorical values must be among the categories observed in the development data, and numerical values must remain within their observed ranges. Academic counts must be integers, and semester grades must be generated to two decimal places.

Each counterfactual returned by DiCE will be tested independently using the fixed model to confirm whether it actually reverses the original prediction. A counterfactual will be accepted only if it reverses the predicted class, modifies only the permitted features, leaves all other features unchanged and satisfies the value and dependency checks described in Section 3.2. All rejected or unverifiable counterfactuals and unsuccessful searches will be recorded without correcting invalid alternatives or making additional search attempts.

#### 4.1 Experimental conditions

| Experiment | Planned procedure |
| --- | --- |
| Attribution simplification | TreeSHAP and LIME: full (30), top-10, top-5 and top-3, ranked by absolute magnitude with original feature order resolving ties. Retain signs and original reference or intercept without refitting. Experimental attributions: full (31) only. |
| Counterfactual simplicity | Evaluate all unique accepted alternatives and the simplest separately. Select by fewest changed original features, then smallest full-profile Gower distance, then lexicographic raw values in fixed feature order. Do not remove changes from an accepted alternative or assume a global minimum. |
| Stability | LIME and DiCE: five seeds (42-46) with the original input unchanged, reusing the baseline. No repeated-seed test for TreeSHAP under its fixed deterministic configuration. |
| Robustness | Primary only: up to three distinct valid controlled profiles per student. Select the nearest profile by Gower distance across all nonconstant original features, then the nearest unused profiles with different feature or dependency-group targets; fill remaining slots with the nearest unused profiles if needed. Ties follow the comparison-slot order. Use the same profiles for all three methods at baseline settings. |

For robustness testing, reuse valid student profiles from the earlier individual and grouped feature modifications. No new modifications will be introduced, and failed runs will not be replaced. A maximum of 1,380 explanation runs is planned across all experiments.

### 5. Evaluation Criteria

#### 5.1 Model responses

Record the original and modified dropout probabilities and their difference, Δp = p(x′) − p(x). Changes within ±10⁻⁶ count as unchanged for direction checks, without altering the strict classification threshold. Global summaries will use mean signed and absolute changes, median signed change, directional proportions, class-change rate and valid coverage. Separate ordered directions, fallbacks, zero crossings and binary p(1) − p(0) contrasts. For nominal alternatives, average within student first. For matched academic comparisons, calculate the joint response minus the sum of the two individual responses only when all profiles are valid; this measures probability-scale non-additivity, not a particular tree interaction. Report local individual and grouped responses and coverage separately.

Predictive performance will be recorded using ROC-AUC as the principal measure, alongside average precision, accuracy, precision, recall, F1, log loss and confusion matrices. These are not faithfulness measurements.

#### 5.2 Faithfulness and simplicity

Each method will be evaluated based on what it aims to explain, rather than using a single faithfulness score for all three methods.

**TreeSHAP - Does attribution magnitude correspond to observed model sensitivity?** For each student and feature, define observed sensitivity as the mean absolute probability change across valid distinct individual replacements. Exclude grouped responses from this measure; features with no valid individual comparison have missing sensitivity, not zero. Compare these sensitivities with absolute SHAP contributions using Spearman rank correlation. At each explanation size, measure the share of total observed individual sensitivity covered by the retained features and the proportion of retained features with comparable evidence. Grouped responses will be assessed separately by comparing the absolute value of the sum of signed contributions for the actual changed features with the absolute joint model response. Higher rank correlation and sensitivity retention support correspondence with observed model behavior. These tests assess sensitivity, not exact Shapley values; replacement magnitudes, available alternatives and reference values differ.

**LIME - Does the fitted local surrogate reproduce independent model responses?** Apply the primary full and reduced surrogates to the independently modified profiles, retaining the original intercept and exact fitted transformations. Measure:

- **Prediction MAE:** mean absolute difference between model and surrogate predictions at the modified profiles.
- **Directional agreement:** proportion of model and surrogate changes with matching increase, decrease or unchanged directions.
- **Prediction-change MAE:** mean absolute difference between their changes relative to their respective original predictions.

Evaluate individual and grouped profiles separately, using the same eligible profiles across explanation sizes. Measure coverage as successful evaluations divided by available distinct valid profiles. Lower errors and higher directional agreement support local fidelity on these independent inputs. LIME’s internal fitting score is not a substitute for this test.

**DiCE - Does the complete proposed alternative reverse the prediction?** Measure reversal among verified unique returned alternatives, acceptance among all unique returned alternatives (including rejected or unverifiable ones), and the proportion of all selected students receiving at least one accepted alternative. These distinguish model-level faithfulness, constraint validity and availability. A verified reversal does not establish isolated feature effects or practical feasibility.

To assess the trade-off with simplicity, compare full, top-10, top-5 and top-3 explanations by feature count, retained absolute contribution or coefficient share, reconstruction error at the original profile and independent faithfulness. A small reconstruction error may conceal omitted contributions of opposite signs. For DiCE, compare changed-feature count, full-profile distance, dependency involvement and actual value changes for all accepted alternatives and separately for the simplest.

#### 5.3 Agreement and disagreement

Compare TreeSHAP and LIME using Jaccard similarity for top-feature sets, Spearman correlation for full absolute rankings and sign agreement among shared nonzero terms. Compare each attribution top-k set with DiCE changed-feature sets using Jaccard similarity and the proportion of counterfactual changes covered. Keep all accepted alternatives and the simplest separate; retain attribution features that DiCE holds fixed.

Select up to two distinct diagnostic cases per category: the lowest top-5 TreeSHAP-LIME overlap, then the lowest mean top-5 coverage of the simplest accepted DiCE alternative by both methods. If multiple students meet the same selection criteria, select the student with the smallest ID. If there are not enough eligible students, proceed with those available without selecting students who do not meet the criteria.

To understand why the explanation methods disagree, examine the effects of different random seeds, relationships between features, LIME's approximation of model behavior and the validity of its generated samples, restrictions on DiCE, differences in what each method aims to explain, and the effects of simplifying explanations. The reference data and kernel settings may also help explain disagreements, but these settings will remain unchanged.

#### 5.4 Stability and robustness

For stability, compare all eligible unordered seed pairs of LIME and DiCE (up to ten pairs per student). For robustness, compare the original and modified-profile explanations of all three methods. Attribution comparisons will use Jaccard overlap of included features, Spearman correlation of full absolute rankings, mean absolute differences in signed contributions or coefficients and sign agreement among shared nonzero terms. For reduced explanations, use the union of selected features for signed differences, assigning zero only to omitted terms. LIME robustness also examines changed feature conditions and the difference between reconstruction errors at the two anchors.

For DiCE, compare simplest accepted alternatives by changed-feature overlap, number of changes, distance from each query and distance between proposed profiles. Separately compare the unions of changed features across all accepted alternatives from each run. Record successful runs, eligible pairs and changes in availability.

Evaluate robustness by considering which feature values changed, how different the modified profile is from the original and how the model responded. Changes in explanations may be reasonable when predictions also change. However, large changes in explanations when the student profile or prediction changes very little will require further investigation. The closest valid modified profiles may still contain considerable changes in individual feature values. Therefore, the findings may not be sufficient to assess the part of H3 concerning small changes.

For DiCE, focus primarily on cases where the original and modified profiles have the same predicted class. Analyze cases where the predicted class changes separately, since DiCE will then search for alternatives leading to a different target class.

#### 5.5 Shortcut faithfulness

Use the independent 0/1 contrasts to assess the full experimental-model explanations:

- **TreeSHAP:** Examine the shortcut's rank and share of absolute contribution magnitude. Use Spearman correlation across students to compare attribution magnitude with observed shortcut sensitivity. Also check whether the attribution sign agrees with the effect of the original shortcut value compared with its alternative.
- **LIME:** Shortcut rank and share of absolute coefficient magnitude; prediction error at both shortcut values, directional agreement and prediction-change error using the original surrogate.
- **DiCE:** Shortcut inclusion and composition (shortcut-only, combined, or no shortcut) among accepted alternatives, with simplest alternatives separate. Among students whose class can be reversed by toggling only the shortcut, measure the proportion for whom an accepted shortcut-only alternative is discovered, including failed searches in the denominator.

Evaluate prominence, correspondence with observed reliance and discovery of known reversals separately. No required shortcut rank or exact attribution magnitude is assumed. A valid counterfactual without the shortcut is not necessarily unfaithful.

#### 5.6 Potential stakeholder usefulness

Compare the predicted probability and class alone with the information added by baseline primary-model explanations for all selected students, including three preselected cases for detailed assessment.

**SR1:** Check whether the displayed explanation identifies features, communicates recorded or proposed values, describes their relationship to the prediction, and conveys direction and magnitude. These five checks assess what is communicated, not whether one method is more useful. For TreeSHAP and LIME, also check whether both contribution signs remain visible when both are present in the full explanation. Check whether important relationships between features are communicated when their omission could lead to misinterpretation, considering the documented feature dependencies and what the explanation aims to convey. For example, approved units may need to be interpreted alongside enrolled workload. Record each check as satisfied, not satisfied, not applicable or unavailable. Information added by the researcher does not automatically satisfy a content check.

**SR2:** Use the faithfulness and simplicity measurements to assess what information remains or is omitted across explanation sizes. For DiCE, consider the number and nature of changes alongside validity. No fixed feature count is assumed to be ideal.

**SR3:** Use the combined domain and stakeholder literature mapping to examine the potential relevance of features included in or omitted from explanations for academic advising. Distinguish findings supported by domain literature, stakeholder literature and researcher interpretation. For the three detailed student cases, examine whether the explanations make sense from an educational perspective and are relevant in practice.

Classify each feature change in accepted DiCE counterfactuals as potentially actionable, conditionally actionable, not actionable or uncertain, considering the direction of the change, timing and individual circumstances. Previous academic qualifications and grades, as well as completed first-semester academic outcomes, generally cannot be changed retrospectively. Counterfactuals showing a change from Graduate to Dropout will be used to understand model behavior rather than recommend actions to advisors.

Use all attribution sizes and the simplest accepted DiCE alternative for the main content comparison; summarize other accepted alternatives separately. Distinguish technical validity, practical feasibility and potential advising relevance.

#### 5.7 Reporting and comparison rules

The evaluation will use saved model responses and explanation records without additional model queries or generation. Summarize repeated measurements within student first, then report medians, interquartile ranges, valid counts and relevant means or rates overall and by category. Compare explanation sizes using common eligible students and profiles alongside available-case summaries; use the original matched typical-unusual pairs and retain match quality. Spearman correlations require at least three comparable observations and nonconstant vectors, with average ranks for ties.

Report coverage using the relevant denominator: planned slots, attempted grouped replacements, distinct valid profiles, verified runs, eligible pairs, returned or accepted alternatives, or selected students. Report grouped-fallback coverage as valid divided by attempted grouped slots, separately from the number of unique valid profiles. Stakeholder content percentages use applicable available assessments; actionability proportions are summarized within alternatives and then students. Distinguish missing, undefined and not-applicable evidence from valid zero values. Include all unsuccessful attempts.

### 6. Interpretation of Evidence

Model behavior and explanation content will be assessed separately against DE1-DE5 as consistent, inconsistent, mixed or inconclusive. Educational plausibility alone will not establish faithfulness.

| Hypothesis | Planned assessment |
| --- | --- |
| H1 | Examine how reducing the number of features affects information retention, faithfulness and potential usefulness for academic advising. For DiCE, examine the number of feature changes alongside counterfactual validity. |
| H2 | Compare TreeSHAP, LIME and DiCE in terms of faithfulness, stability and potential usefulness. Investigate where and why their explanations disagree and how well each method reveals the model's reliance on the artificial shortcut. |
| H3 | Compare explanation faithfulness, stability and availability across student categories, particularly between matched typical and unusual students. Examine robustness by considering changes in student features, model predictions and corresponding explanations. Compare information retention and potential usefulness where sufficient evidence is available. |

Each hypothesis will be classified as supported, partially supported, not supported or inconclusive based on the available evidence. No fixed numerical thresholds, formal significance tests or combined quality score will be used to determine these classifications.

The research question will be addressed by examining where simplicity, faithfulness and potential usefulness can be achieved together and where trade-offs arise. Failures, unsuccessful searches, information loss and limitations will be reported alongside favorable findings.

The selected student cases will illustrate specific circumstances rather than represent the entire student population. Conclusions will be limited to the model behavior examined and the potential usefulness of explanations for academic advising, without making claims about causal relationships or actual improvements in student-support decisions.


