# Decision Log

**Project:** Evaluating Student Dropout Risk with Explainable AI: Simple but Faithful?

I worked on student dropout prediction, with academic advisors as the intended stakeholders. The research question was whether simpler explanations could remain faithful to model behavior while providing potentially useful information for advising decisions, including for students with unusual profiles. Guided by Lombrozo’s simplicity principle, I formulated three hypotheses: moderate simplification may preserve important information while excessive simplification may obscure it (H1); explanation methods may differ in faithfulness, stability and potential usefulness (H2); and explanations for unusual profiles may be less faithful or stable and respond inconsistently to small input changes (H3).

## Research Scope and Data

- The advising decision focuses on whether a student needs further discussion, investigation or support at the end of the first semester. In this project, simplicity refers to the number of original features presented or changed.
- I used the [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) dataset from the UCI Machine Learning Repository. To define a binary prediction task, I excluded 794 students with unresolved Enrolled outcomes. I also removed six second-semester predictors to avoid using later academic information. This left 3,630 students and 30 predictors. The study remains retrospective because the availability of every retained feature at the intended advising point could not be established.
- I used a stratified 80:20 development–test split with five-fold cross-validation to retain more data for final model training. Detailed data exploration and dependency analysis were restricted to the development set.

## Feature Preparation and Predictive Models

- Since the focus is explanation simplicity, I kept all 30 predictors. Rare categories, documented unknown values and meaningful academic zeros were also preserved rather than merged, imputed or removed.
- Feature representation was based on meaning rather than numerical codes. I used dense one-hot encoding for nominal features to preserve explicit zeros in XGBoost, with unseen categories represented by all-zero indicators. Application order remained ordinal in the predictive model.
- XGBoost was selected for its ability to capture nonlinear relationships and interactions. The focus was on evaluating explanations rather than optimizing predictive performance. Both model conditions used identical training settings and validation folds, with preprocessing fitted within each fold. I retained the original class distribution and kept the fitted models fixed throughout the explanation study.
- For the shortcut experiment, I added a binary feature with a 90% probability of matching the target to a separate XGBoost model. This intentional target leakage was limited to the experimental model to investigate whether explanations could reveal the model’s reliance on the shortcut. Its actual influence was tested independently.

## Domain and Stakeholder Grounding

- I reviewed nine educational studies and developed five qualitative domain expectations. Differences in student populations, educational settings and measurements were considered when interpreting the literature rather than establishing fixed feature rankings or numerical expectations.
- Following the project guidelines, I used seven sources, including published research and practitioner-based evidence, to establish three stakeholder requirements: meaningful individualized information, simplicity and information preservation, and potential decision relevance. Since no academic advisors participated directly, the assessment focused on potential usefulness.
- All 30 features were mapped to the literature to guide interpretation without prescribing which features explanations should highlight. Domain alignment, faithfulness and advising relevance were assessed separately.

## Independent Model Behavior

- I used controlled feature modifications to understand model behavior independently of the explanations. The resulting responses represent model behavior under specific changes, not causal effects or exact feature attributions.
- Global testing covered 13 individual targets and one joint academic test across all 726 held-out students. Local testing considered all 30 predictors to support a more comprehensive evaluation of individual explanations.
- Feature-specific replacement magnitudes and limited fallbacks were used to account for differences in feature scales and meanings. Where replacement values were needed from development records, Gower distance and relevant context requirements guided donor selection without using outcomes or model predictions.
- Dependency analysis informed the consistency rules for modified profiles. Financial indicators remained separate because all eight combinations occurred in development, whereas economic values required joint-support checks. Data exploration showed that approved units plus units without evaluations exceeded enrolled units in 65 development records. Evaluation counts could also exceed enrolled units. Therefore, I did not enforce these constraints when modifying student profiles.
- Individual changes took priority, with grouped replacements permitted for approved units and grade, nationality and international status, course and attendance mode, and the three economic indicators. Unrelated existing irregularities were preserved rather than repaired. Grouped responses were evaluated separately from individual sensitivity, while matched individual and joint academic changes were used to examine non-additivity.

## Student Selection and Explanation Methods

- I selected 60 students from the 726 held-out records, divided equally into typical, unusual and difficult groups. Unusualness was defined using rare or unseen characteristics, joint contexts and distance from training profiles. Typical students were matched to unusual students by predicted class, correctness and probability where possible. Difficult cases included classification errors and near-threshold predictions. The sample was intended for comparison rather than population representation.
- TreeSHAP, LIME and DiCE were selected for their different objectives: feature contributions, local approximation and prediction-reversing alternatives. Using the same students across methods allowed direct comparisons, while retaining standard implementations made it possible to examine their limitations. I selected one student from each group for detailed stakeholder assessment and kept the same cases regardless of explanation outcomes.
- For TreeSHAP, I used interventional explanations on the probability scale with a shared background of 100 development records. Signed one-hot contributions were combined by original feature so that explanation size reflects student characteristics rather than encoded columns.
- LIME used all original features, with application order treated categorically to avoid fractional positions. Generated neighborhoods were inspected without repair or filtering, and out-of-range surrogate outputs were not clipped. The fitted transformations were saved to evaluate the same surrogate on independent profiles.
- I used DiCE Random Search and limited changes to 12 academic, financial and institutional features, with the shortcut additionally permitted in the experimental model. Acceptance required class reversal, permitted changes, fixed-feature preservation and consistency checks. The simplest accepted alternative was selected by the fewest changed features, followed by Gower distance.
- To understand the effect of simplification, primary-model TreeSHAP and LIME explanations were shortened to 10, 5 and 3 features without refitting. DiCE simplicity was measured by the actual number of changes. I used five seeds for LIME and DiCE stability and three nearby valid profiles per student for robustness. Reusing the same modified profiles ensured comparable inputs across methods.

## Evaluation and Interpretation

- Since the three methods make different explanatory claims, I used method-specific faithfulness measures. TreeSHAP was compared with observed individual feature sensitivity, LIME with independent predictions and prediction changes, and DiCE with verified reversal, validity and availability. Prediction reconstruction and contribution retention were not treated as sufficient evidence of faithfulness.
- Agreement between methods was not treated as proof of accuracy. I kept attribution rankings independent of DiCE’s permitted features because search restrictions may contribute to disagreement. I selected six cases to examine disagreements between methods and saved the assessments of these cases and the stakeholder cases separately, along with their supporting evidence.
- Stability and robustness were assessed separately because explanations may legitimately change when model behavior changes. Class-changing DiCE comparisons were also considered separately because the target class changes. To avoid giving greater weight to students with more available comparisons, measurements were summarized within each student first. Unavailable evidence was not treated as a zero response.
- For stakeholder assessment, I considered whether the explanations provided enough information about each student and whether that information could support advising decisions. I also examined whether the changes suggested by DiCE were practically possible at the intended advising point. Past academic results cannot be changed retrospectively, and Graduate-to-Dropout alternatives were used to understand model behavior rather than recommend actions.
- Unfavorable findings and unsuccessful explanation attempts were retained without modifying methods or retrying searches to obtain better results. I assessed the hypotheses descriptively, without arbitrary success thresholds or formal significance testing.

## Implementation and Reproducibility

- I organized the project into five interconnected notebooks with shared artifacts, reusable functions and checkpoints to avoid repeating expensive computations. The final evaluation reused saved model responses, explanations and assessments rather than generating new experiments.
- Archive verification was based on content and compatibility checks rather than fixed historical ZIP hashes, since archive fingerprints can differ without changes to scientific results.
- I verified each notebook independently in a fresh runtime using reference inputs where applicable and retained the original artifacts. These checks establish stage-level reproducibility.
