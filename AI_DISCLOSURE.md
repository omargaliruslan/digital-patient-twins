# Disclosure of AI assistance

The course rules require stating where and how AI tools were used. This is that statement.

**Tool:** Claude (Anthropic), an AI assistant, used in an agentic coding environment.

**What the AI assistant did**
* Drafted the repository structure, the Python modules in `src/` and `scripts/`, the tests, the Dockerfile and the CI workflow.
* Ran the experiments in a sandbox, debugged them, and generated the figures and `results/` files by executing this code.
* Drafted the report text, the Model Card, the case study, the 2030 essay, the rollback plan and the defence guides.
* Searched for and checked sources for the case study and the essay (JAMA Internal Medicine, the EU AI Act Digital Omnibus,
  the FDA PCCP guidance, the EHDS regulation, USENIX Security 2022).

**Rules followed**
* No number was typed by hand into the report. `scripts/build_reports.py` reads every value from `results/`, and those files
  are produced by running the code in this repository with fixed seeds.
* No result, citation, repository URL or deployment is invented. Where something could not be done in the build
  environment (building the Docker image), the report and README say so.

**What the author must do and confirms**
* Re-run `make all` and `make test` on their own machine, and read and understand every module before the viva.
* Make their own commits for any changes, so that the Git history reflects individual work.
* Be able to explain every method, number and limitation (see `docs/defense_guide_en.md` / `docs/defense_guide_ru.md`).
