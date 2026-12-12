# Defence guide (English)

Numbers are taken from `results/`; if you re-run and anything changes, update the speech too.

## 1. The 3-minute opening statement (no slides)

> "My project asks whether a hospital that cannot share records can share *synthetic* patients instead. The thesis I was given is: *synthetic patients are private only if they are useless.*
>
> I used the public UCI Heart Disease data: 596 patients from Cleveland and Budapest to build everything, and 322 patients from Switzerland and Long Beach as a hospital the models never saw.
>
> **Evidence for the thesis.** When I release noisy copies of patients, utility and privacy really do trade off: a little noise keeps the signal but lets an attacker recognise training patients (membership-inference AUC 0.76). Enough noise to stop the attack destroys the signal. The same happens at the extremes of my VAE: with β = 0.5 the attack reaches 0.58, and with β = 4 the latent space collapses and the synthetic data is worse than useless (AUC 0.37).
>
> **Evidence against the thesis.** A VAE with β = 1 gave synthetic patients on which a classifier reaches AUC 0.885 on *real* test patients, against 0.898 when trained on real data. The membership attack on that synthetic table was 0.52, essentially chance. So on this dataset, with this attack, synthetic patients were both useful and, empirically, private. That falsifies the thesis in its strong form.
>
> **But I don't claim victory.** First, my attack is one of many and gives no guarantee; only differential privacy would. Second, the utility that was lost is not spread evenly: the model trained on synthetic data has a lower AUC for women (0.83 vs 0.88), and women under 55 are so few (108 patients, 11 with disease) that I cannot certify fairness for them at all. Third, my clustering showed that a stable, good-looking split appears even in pure noise, so I validated clusters only against an external outcome.
>
> Finally, the deployed risk model shows the Epic Sepsis lesson: AUC 0.885 internally, 0.743 in the new hospitals, and it under-predicts risk. My drift monitor catches the change in inputs, but only labels can show the model is wrong. That is why my rollback plan requires a labelled audit.
>
> My conclusion: synthetic patients are not *automatically* useless when private. But privacy has to be measured, the cost has to be checked per subgroup, and the word 'synthetic' is not a privacy guarantee."

## 2. The project in simple words
* **Stage 1:** I grouped patients without telling the computer who was sick. It found two groups: older patients with exercise chest pain (70% sick) and younger ones without it (22% sick). I checked that this is not an illusion by running the same method on fake data with no structure.
* **Stage 2:** I trained two programs that invent new patients: a VAE (compress, then decompress with noise) and a GAN (a forger against a detective). Then I trained a disease predictor on the invented patients and tested it on real ones.
* **Stage 3:** I checked whether the predictor misses disease more often in women or older people, and whether an attacker can tell which real patients were used for training.
* **Stage 4:** I wrapped the predictor in a web service with input checks and a warning label, tests, Docker and CI, and a monitor that notices when incoming patients look different.
* **Stage 5:** I compared all this with a real failure: Epic's sepsis model looked good at home and did much worse elsewhere.

## 3. Every method: what, why, limitation

| Method | What it does | Why I chose it | Where it breaks |
|---|---|---|---|
| k-means | assigns each patient to the nearest of k centres | fast, stable here (bootstrap ARI 0.86), easy to profile | assumes round, similar-sized clusters; always finds k groups, even in noise |
| Ward agglomerative | merges patients bottom-up, minimising variance | deterministic, no random start, a second view | unstable under resampling here (ARI 0.48); O(n²) memory |
| DBSCAN (tested) | clusters by density | finds arbitrary shapes and noise | our data is one continuous cloud, so it gave one cluster plus noise at every ε; it also needs good distances in 22-D mixed data |
| PCA | linear projection on the directions of maximal variance | keeps global distances best (Spearman 0.76) | misses non-linear structure |
| t-SNE | keeps local neighbours | best local trustworthiness (0.95) | distances between islands and cluster sizes are meaningless; depends on perplexity |
| UMAP | graph-based neighbour embedding | fast, local + some global structure | the same caveat on distances |
| Silhouette / DB / CH / bootstrap ARI | separation, compactness, stability | the assignment asks for ≥3 criteria; they measure different things | all of them can look good on structureless data (null model) |
| β-VAE | encoder → latent Gaussian → decoder; β weights the KL term | handles mixed data with a proper likelihood, gives a latent space to plot and interpolate | blurs rare patterns; posterior collapse at high β |
| WGAN-GP | generator vs critic using the Wasserstein distance with a gradient penalty | more stable than the original GAN, which has a mode-collapse problem | needs tuning, under-generated the disease class, easier to detect (C2ST 0.75) |
| TSTR | train on synthetic, test on real | measures *utility* directly | a single easy task can hide losses on rare patterns |
| C2ST, KS/TVD, coverage | detectability, marginals, support | fidelity from three angles | coverage depends on k and on the distance metric |
| DCR, distance MIA | how close synthetic rows are to training rows vs unseen rows | simple, interpretable privacy audit | only one attack; no guarantee |
| Loss-threshold MIA | does the model fit training patients unusually well? | standard baseline (Yeom 2018) | weaker than shadow-model attacks |
| Equal opportunity, equalized odds, demographic parity | group gaps in TPR, FPR and positive rate | in medicine a missed disease (TPR) is the key harm | the metrics are mutually incompatible when prevalence differs |
| Group thresholds, reweighing | post-processing and pre-processing mitigation | simple and transparent | thresholds use sex at decision time; small groups give noisy thresholds |
| PSI + KS | distribution shift per feature | PSI = effect size, KS = significance; together they avoid false alarms | they see inputs only, not concept drift |

## 4. What failed and what I changed
* Ward clustering was unstable, and the two methods agree only moderately (ARI 0.50). I report this instead of hiding it.
* The GAN under-generates sick patients (prevalence 0.39 vs 0.41) and is easier to detect than the VAE.
* VAE β = 0.1 overfits: validation NLL ≈ 26 with a huge SD. β = 4 collapses (0 active units).
* My first fidelity metric gave NaN on real data with missing values. Fixed with explicit `dropna`.
* The served model failed in the clean API environment (it needed pyarrow) because the encoder stored pandas objects. I caught this by running exactly the container's files in a fresh environment, and fixed it by storing plain floats.
* Docker Hub was unreachable from the build environment, so the image is built by CI, not locally.

## 5. The ten typical questions

1. **"Your silhouette score is high. Why might that not mean the clusters are real?"**
   My silhouette is actually modest (0.19), and a single Gaussian blob with the same covariance gives 0.16. It is even *equally stable* (bootstrap ARI 0.87 vs 0.86). k-means always cuts a blob reproducibly. What makes my split real is external validation: it separates angiographic disease 70% vs 22% (Cramér's V 0.48, p ≈ 10⁻³¹), even though disease was never an input. On null data the association disappears (mean p ≈ 0.5).

2. **"Why this algorithm and not DBSCAN? Where would it break on your data?"**
   I tried DBSCAN with ε from the 50th to the 95th percentile of the 10-NN distance. It always found one cluster plus 2–20% noise, because the patients form one continuum with no density gaps. k-means suits the question "is there a coarse low-/high-risk split?" It would break with elongated or nested groups, with very unequal sizes, and with outliers (they pull the centroids). It also always returns k groups.

3. **"Can you trust distances in your t-SNE or UMAP plot?"**
   Local neighbourhoods yes (trustworthiness 0.95 / 0.93), global distances no (Spearman with the true distances 0.58 / 0.50 vs 0.76 for PCA). In my perplexity sweep (5, 30, 100) the same data looks fragmented or smooth. Cluster sizes and gaps in t-SNE are artefacts, so I never draw conclusions from them.

4. **"What happened when you increased β in the VAE?"**
   The KL term pushes the posterior towards the prior, so latent units switch off: 4 → 3.6 → 1 → 0 active units at β = 0.5, 1, 2, 4. Privacy improves (MIA 0.58 → 0.52 → 0.50) and reconstruction worsens. At β = 4 the decoder ignores z and outputs the average patient, so TSTR AUC falls to 0.37. That is posterior collapse, and it is the literal case of "private because useless".

5. **"How do you know your GAN has not collapsed?"**
   A concrete test: I split the real training patients into 6 k-means modes and check that every mode gets at least 25% of its expected synthetic mass. The WGAN-GP misses 0 modes, its coverage is 0.95 and all rows are unique. To prove the test works, a deliberately collapsed generator misses 1.8 modes on average with coverage 0.73. The training curves also show a stable critic estimate and a near-zero gradient penalty. Partial collapse remains: it under-generates the disease class.

6. **"Did synthetic data really help, and what is the uncertainty on that result?"**
   It did not *improve* on real data. It came close: TSTR AUC 0.885 ± 0.035 vs 0.898 ± 0.033 (5 seeds, test n = 179). The difference is smaller than the seed-to-seed SD, so I cannot say they differ. The benefit is privacy: a random forest trained on real data leaks membership (AUC 0.70), and on synthetic data it does not (0.49), at a cost of about 0.02 AUC. The uncertainty is large because the test sets are small.

7. **"Which fairness metric did you choose, and what does it cost the others?"**
   Equal opportunity (TPR gap), because the main harm is missing disease. Prevalence differs (women 0.21, men 0.50), so demographic parity would require flagging healthy women or ignoring sick men. Equalising TPR with thresholds cut the gap from 0.107 to 0.040 for about 0.7 points of accuracy, but it raises women's FPR and uses sex at decision time. When base rates differ you cannot have calibration and equal error rates at the same time.

8. **"Who could be harmed by this system, and would you sign the Model Card?"**
   Women, especially those under 55: few in the data, lower TPR in point estimate, CI 0.23–0.89. Patients in other hospitals (risk under-predicted: 0.59 vs 0.82). Anyone falsely reassured by a "low" score. I would sign the card as an accurate description of a *research prototype*. I would not sign a card claiming clinical use: that needs prospective, multi-site, modern validation and regulatory review.

9. **"Your PSI alert fired. Is it data drift or concept drift, and what do you do first?"**
   PSI alone can only show *data* drift: the inputs changed. First check the pipeline, because the cheapest explanation is often a bug: in my simulation, cholesterol in mmol/L, or zeros used as missing values (all of Switzerland). Then label an audit sample. If AUC holds but calibration fails, recalibrate. If AUC falls, it is concept drift: retrain and re-validate. If a subgroup collapses, roll back. In my gradual simulation the first alert came in month 7, when AUC had already fallen to about 0.77.

10. **"What does your CI pipeline check, and what does it miss?"**
    It checks lint (ruff), that the model retrains from raw data, 24 tests (API contract, validation, encoding, PSI/KS, privacy and fairness metrics), and that the Docker image builds and answers `/predict` with the disclaimer. It misses: whether the model is still *good* (no performance or fairness thresholds in CI), the slow experiments (stages 1–3 are not re-run), data drift in production, security scanning and load testing.

## 6. Possible unseen scenarios
* **"A new hospital is added and the data doubles. What breaks first?"** Calibration and the site-specific coding (the missing-value codes, "slope unknown"). PSI alerts immediately. The clusters may start to follow hospital instead of physiology. I would re-fit the encoder, check missingness per site, use site-stratified validation and recalibrate per site.
* **"The hospital wants the synthetic table published openly."** Not on an empirical audit alone. Use a DP generator with a stated ε, run stronger attacks (shadow models, outliers), check per-subgroup utility, and get governance approval.
* **"A patient asks to be removed from the training data."** Retrain the generator without the patient and regenerate. Synthetic rows derived from the patient may still reflect them, so the old release should be withdrawn. Machine unlearning is the open alternative.
* **"Someone feeds the API values in different units."** Validation rejects impossible values (cholesterol below 80 mg/dl). Plausible-but-wrong values pass, so PSI on the logged inputs is the second line.
* **"What if you had 100× more data?"** Membership attacks usually get weaker per record, but rare patients stay exposed. The GAN would probably improve. I would add DP and per-subgroup TSTR.
* **"Remove sex from the model — is it fair now?"** The EO gap shrank (0.034), but AUC dropped (0.869), and the information is still partly present through proxies (chest-pain type, exercise angina). It is unawareness, not fairness.

## 7. Limitations to say before the examiner does
Small sample (596), 1980s data, 70% men, referral population; one attack family; no DP; no hyper-parameter search for the GAN; TSTR on one fairly easy task; subgroup intervals are very wide.
