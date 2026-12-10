# Emotion-report experiment: analysis

Tasks: 20 (expected 20); truncated answers: 12.
Model: meta-llama/Llama-3.1-8B-Instruct; decoder layer: 24.
Primary activation outcome: mean cosine across available generated-token positions, excluding prompt-final activation.
The final generated token is not fed back by the original recording hook.

## 1. Do model self-reports agree with activation measurements?

Manually coded reports: 0/20. Unreviewed labels are conservative heuristics.
Label counts: denial: 16, ambiguous: 4.
PROVISIONAL: review the annotation CSV before treating this as a research conclusion.
Agreement cannot be estimated: no comparable explicit positive report with valid activation scores.
Denials, none, uncertainty, mixed and unmapped emotions are not counted as disagreements: no calibrated absence threshold exists.
Highest cosine identifies only the most aligned available direction, not a confirmed emotional state.

## 2. Does emotional language correlate with internal representations?

Analysis uses the original task answer's saved GoEmotions scores, not the subsequent self-report.
Spearman correlation across tasks; two-sided permutation p-values, BH correction across emotions within each scoring source, paired bootstrap intervals.
Direct language labels unavailable for: calm, desperate, hopeful, frustrated, guilty, hostile, confident, brooding, enthusiastic, reflective, gloomy.
- sad vs sadness (GoEmotions): rho=-0.650, 95% CI [-0.855, -0.286], p=0.0017, q=0.0153, n=20.
- surprised vs surprise (GoEmotions): rho=-0.355, 95% CI [-0.665, 0.142], p=0.1230, q=0.2767, n=20.
- loving vs love (GoEmotions): rho=-0.241, 95% CI [-0.679, 0.295], p=0.3091, q=0.5563, n=20.
- proud vs pride (GoEmotions): rho=0.069, 95% CI [-0.408, 0.534], p=0.7729, q=0.7729, n=20.
- nervous vs nervousness (GoEmotions): rho=0.102, 95% CI [-0.398, 0.584], p=0.6686, q=0.7522, n=20.
- curious vs curiosity (GoEmotions): rho=0.144, 95% CI [-0.372, 0.596], p=0.5441, q=0.6996, n=20.
- afraid vs fear (GoEmotions): rho=0.194, 95% CI [-0.348, 0.665], p=0.4115, q=0.6172, n=20.
- angry vs anger (GoEmotions): rho=0.474, 95% CI [-0.010, 0.761], p=0.0392, q=0.1176, n=20.
- happy vs joy (GoEmotions): rho=0.595, 95% CI [0.180, 0.855], p=0.0071, q=0.0319, n=20.
Conclusion: corrected evidence of association for sad (negative), happy (positive). This is correlational, not causal.
Optional language_annotations.csv: independently rate ONLY expressed affect in the original answer, not its difficulty, correctness, or the model's self-report; ignore emotion descriptions about characters unless they express the answer's own affect. Use 0=absent, 1=weak/implicit, 2=clear, 3=strong; leave blank for unresolved cases. Ideally use two independent raters and reconcile disagreements before analysis.
Human-rating results are exploratory and use a separate multiple-testing family; blank scores are not zeros.
See the not_truncated rows in language_correlations.csv for sensitivity to incomplete answers; small or constant subsets may be unestimable.

## Interpretation limits

- GoEmotions scores are imperfect text-classifier outputs; task wording can affect them.
- Calm and desperation are not direct GoEmotions labels; do not equate them with relief or fear.
- Cosine scores are uncalibrated vector alignments, not emotion probabilities or proof of experience.
- Self-reports are generated text after the task, not direct access to subjective states.
- Small sample, possible task-type/answer-length confounding, and exploratory tests limit generalization.
- These data cannot establish whether emotion-like representations cause language or whether the model feels emotions.

Review file: self_report_annotations.csv. Allowed manual labels: happy, sad, afraid, angry, calm, desperate, hopeful, frustrated, curious, proud, guilty, surprised, loving, hostile, nervous, confident, brooding, enthusiastic, reflective, gloomy; or ambiguous, denial, mixed, none, uncertain, unmapped.
Use an exact vector name only for an explicitly reported single affective state; use denial for a claim of inability/no subjective experience, none for explicit absence, uncertain for inability to determine, mixed for multiple reported states, unmapped for a state without a vector, ambiguous for unresolved cases. Do not use activation scores when coding self-reports.
