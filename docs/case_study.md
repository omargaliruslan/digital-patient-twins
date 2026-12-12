# Case study: the Epic Sepsis Model and its external validation

**Original purpose.** The Epic Sepsis Model (ESM) is a proprietary early-warning score built into Epic's electronic health record. It is a penalized logistic regression that recalculates a sepsis-risk score every 15 minutes and fires an alert above a hospital-chosen threshold, so that clinicians start antibiotics earlier. Epic developed it on about 405,000 encounters from three US health systems (2013–2015), and its internal documentation reported an AUC of 0.76–0.83. The model was deployed in hundreds of US hospitals [1].

**What external validation found.** Wong et al. (2021) evaluated the ESM independently at Michigan Medicine: 27,697 adults, 38,455 hospitalizations, sepsis in 7% [1]. With the hospital's alert threshold (score ≥ 6, inside Epic's recommended 5–8 range) they found:

| | Developer documentation | Independent validation |
|---|---|---|
| AUC (hospitalization level) | 0.76–0.83 | **0.63** (95% CI 0.62–0.64) |
| Sensitivity / specificity at threshold 6 | – | 33% / 83% |
| PPV | – | 12% (about 8 alerts to evaluate per true case) |
| Alert burden | – | 18% of all hospitalizations |
| Sepsis cases missed | – | 67% |

**Why the numbers diverged (validation limitations).** (1) *Timing and leakage:* Wong et al. excluded scores computed after sepsis onset. When they included scores up to 3 hours after onset, the AUC rose to 0.80, which suggests that much of the apparent skill comes from signals that clinicians had already acted on (for example, a lactate test that was ordered because sepsis was suspected) [1]. (2) *Outcome definition:* the label used in development is not the composite CDC/ICD-10 definition used by Wong et al. A model is only as good as its label. (3) *Opacity:* because the model is proprietary, hospitals could not inspect the features, the training population or the calibration before deployment. The accompanying editorial argues that external validation should come before deployment, not afterwards [2].

**Real-world performance and bias.** An AUC averaged over a whole hospital hides who is missed. The study cohort was 57% women with a median age of 56 [1]. Subgroup performance (by sex, age, race or ward) was not part of the vendor's public information. In practice a score that alerts on almost one in five admissions causes *alert fatigue*: clinicians learn to ignore it, so even its true positives lose value. Thresholds tuned at one site transfer badly to a site with different prevalence, coding practices or workflows.

**Lessons for my project (tied to my results).**

1. *My own model shows the Epic pattern in miniature.* The logistic-regression risk model reaches a 5×5-fold cross-validated AUC of 0.885 ± 0.003 in the development hospitals (Cleveland, Budapest). In the two hospitals it never saw (Switzerland, VA Long Beach) the AUC falls to 0.743, and the model under-predicts risk badly (mean predicted 0.59 vs observed prevalence 0.82). Internal cross-validation would never have revealed this (`results/model_training.json`).
2. *Drift monitors see inputs, not truth.* My PSI/KS monitor raises alerts for the new hospitals (age, sex mix, missing cholesterol coding). It cannot measure the calibration failure without labels, which is why the rollback plan requires a labelled audit sample.
3. *Subgroups first.* My Model Card reports TPR/FPR for sex × age groups with bootstrap intervals. The smallest group (women under 55, n = 108, only 11 with disease) has a TPR interval of 0.23–0.89. The honest conclusion is "we do not know", not "fair".
4. *Leakage by design.* I keep test patients out of every generator, encoder and threshold choice, and I cross-fit the fairness thresholds, so that my numbers do not have the post-onset optimism that inflated the ESM.
5. *Transparency.* All code, data provenance and every number in the report are reproducible from the repository. This is the opposite of a closed vendor model.

**References**
[1] Wong A, Otles E, Donnelly JP, et al. External validation of a widely implemented proprietary sepsis prediction model in hospitalized patients. *JAMA Intern Med.* 2021;181(8):1065–1070. doi:10.1001/jamainternmed.2021.2626
[2] Habib AR, Lin AL, Grant RW. The Epic Sepsis Model falls short—the importance of external validation. *JAMA Intern Med.* 2021;181(8):1040–1041. doi:10.1001/jamainternmed.2021.3333
