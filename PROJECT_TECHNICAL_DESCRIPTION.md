# Cost-Per-Token Sensitivity Prompt Optimizer

## Technical and Research Description

### Abstract

This project is a Python web application for rewriting prompts with the aim of reducing language-model token use and monetary inference cost while retaining a measurable level of response quality. Its central decision mechanism is a four-arm, stochastic multi-armed bandit implemented using Thompson sampling over Beta distributions. For each request, the bandit selects one prompt-rewriting strategy; a Google Gemini model then receives the resulting prompt, and the application estimates response quality and cost. The interface supports both single-prompt experimentation and batch CSV analysis. A local JSON file stores the bandit’s aggregate state across application runs.

The project is best characterized as an adaptive prompt-strategy selection prototype, not as a system that trains or fine-tunes the underlying language model. The bandit learns which of four fixed instruction templates has yielded higher normalized rewards in the application’s observed workload. Reward combines a heuristic quality score with a cost-relative efficiency term. The source also offers a simulated batch mode, which rewrites prompts and synthesizes output metrics without generating model responses. This document describes the implemented system and distinguishes observed functionality from claims that would require controlled empirical evaluation.

**Keywords:** prompt optimization, multi-armed bandit, Thompson sampling, large language model, token cost, Gemini, Streamlit, quality proxy

## 1. Introduction and objective

The application targets a practical inference-cost problem: long or repetitive prompts can increase input-token charges, and verbose generated responses can increase output-token charges. Rather than applying one universal rewrite rule, the application chooses among several prompt styles and updates its strategy-selection policy based on observed outcomes.

For each interaction, the application aims to:

1. accept a task goal and prompt or source text;
2. choose one prompt-rewriting arm;
3. construct a rewritten prompt;
4. optionally send it to the Gemini API;
5. estimate quality, token usage, and monetary cost;
6. convert the outcome into a bounded reward and update the selected arm; and
7. present metrics and, for batch work, an exportable report.

The system’s optimization target is not token count alone. Its reward function gives quality a quadratic influence and compares quality-per-cost against a fixed benchmark. However, the quality value is a hand-crafted textual proxy rather than a human judgment or a separate language-model evaluation. Results should therefore be interpreted as optimization against the implemented proxy and pricing assumptions—not as proof of semantic equivalence, factual accuracy, or general model quality.

## 2. Technology stack and execution environment

### 2.1 Direct dependencies

The dependencies declared in `requirements.txt` are:

| Component | Role in the application |
|---|---|
| Python | Application language and runtime. |
| Streamlit | Web interface, upload controls, metrics, tables, charts, progress feedback, and downloads. |
| `google-genai` | Google Gen AI Python client used to count tokens and generate Gemini responses. |
| NumPy | Beta-distribution sampling for arm selection and numeric summaries. |
| pandas | CSV ingestion, batch result tables, and CSV export. |
| `tiktoken` | Local fallback tokenizer (`cl100k_base`) when Gemini token counting is unavailable. |

The inspected local virtual environment is Python 3.12.7 and reports Streamlit 1.67.0, `google-genai` 3.3.0, NumPy 2.5.4, pandas 3.1.1, and `tiktoken` 0.14.0. These are observations about that environment, not reproducible dependency pins: the project’s `requirements.txt` does not specify versions.

No separate frontend framework, database server, model-training framework, or task queue is declared in the inspected project files. The UI is built directly in Streamlit; persistent bandit state is a local JSON document.

### 2.2 Files and responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Starts or enters the Streamlit runtime, defines the interface, orchestrates single and batch workflows, computes displayed summaries, and produces CSV downloads. |
| `bandit_engine.py` | Defines the four arms, prompt construction, Thompson-sampling selection, reward calculation, state updates, and JSON persistence. |
| `llm_service.py` | Loads API and pricing configuration, calls Gemini, counts tokens, estimates costs, extracts response metadata, and calculates the heuristic quality score. |
| `bandit_state.json` | Stores aggregate run and per-arm statistics used as the persisted bandit state. |
| `secrets.json` | Supplies the Gemini API key and input/output prices per million tokens. Its secret values are configuration, not research results, and must not be published. |
| `requirements.txt` | Lists the direct Python package dependencies. |

### 2.3 Where processing occurs

The Python application and bandit logic execute in the process running Streamlit. Prompt preparation, CSV parsing, quality scoring, reward computation, and state updates occur in that process. For live runs, prompt token counting and text generation use the Google Gen AI client and the configured Gemini model; the request is sent to Google’s service. Bandit state is written to `bandit_state.json` alongside the application code. There is no separate training server or database in this implementation.

The application looks for `secrets.json` in the project directory. The file is expected to contain `gemini_api_key`, `input_per_1m`, and `output_per_1m`. Both prices must be positive. The key is used to initialize the Gemini client, and the prices are used for the application’s own cost calculations.

## 3. System architecture and end-to-end operation

The principal flow can be summarized as:

```text
Streamlit input / uploaded CSV
          |
          v
BanditEngine.select_arm()
          |
          v
build_optimized_prompt(raw text, task goal, selected arm)
          |
          +--------------------------+
          |                          |
          v                          v
Gemini generation (live)       Simulation (batch only)
          |                          |
          +-------------+------------+
                        v
          token, cost, quality estimates
                        |
                        v
          compute_reward() and record_outcome()
                        |
                        v
        updated bandit_state.json + UI/report
```

### 3.1 Application initialization and inputs

`app.py` uses Streamlit’s script-run context to detect direct invocation outside Streamlit and relaunches itself through `python -m streamlit run`. It then configures a wide-layout page, instantiates `BanditEngine`, and displays arm telemetry in a sidebar.

The single-prompt tab accepts a task goal, pasted prompt text, and an optional `.txt` or `.md` file. When a file is uploaded, its UTF-8-decoded content is appended to the pasted text. Pressing **Optimize & Run** selects an arm, builds a prompt, and attempts a live Gemini call.

The batch tab accepts a CSV file, lets the user choose a prompt column and optional task-goal column, and caps processing to a selected number of leading rows. Blank prompt rows are skipped. It offers:

- **Full Live Execution + Bandit Training**, which calls Gemini for each valid row and records outcomes; and
- **Fast Prompt-Rewrite & Token Simulation Mode**, which does not generate a response but computes synthetic output, cost, and quality values before updating the bandit.

The simulation option avoids response generation, but it is not guaranteed to be fully offline: `count_tokens` first attempts the Gemini token-count API, and pricing still has to be loaded from `secrets.json`.

### 3.2 Prompt construction

The selected arm changes the instructions prepended to the user-provided text. Each generated prompt includes a `Task Goal:` field, even when the goal is empty. Arm 4 also preprocesses the input by removing blank lines and exact duplicate lines before inserting it into the prompt.

The prompt templates are static strings. The bandit does not learn new rewrite rules, modify model weights, or synthesize a novel compression algorithm. Its adaptive behavior is the selection of one template from the fixed set.

### 3.3 Model call and output accounting

`llm_service.py` sets the model identifier to `gemini-3.1-flash-lite`. Generation uses `client.models.generate_content`, passing the optimized prompt as content and a fixed system instruction that requests direct, efficient, accurate, structured responses. No sampling configuration or other generation controls are set in the inspected code; resulting model behavior therefore also depends on the provider defaults in effect.

The service extracts response text and usage metadata where available. If prompt or completion token counts are missing, it attempts to count tokens from the prompt or output. The cost estimator applies configured prices per million input and output tokens:

\[
C = \frac{T_{\mathrm{in}}}{10^6}P_{\mathrm{in}}
  + \frac{T_{\mathrm{out}}}{10^6}P_{\mathrm{out}},
\]

where \(T_{\mathrm{in}}\) and \(T_{\mathrm{out}}\) are token counts, and \(P_{\mathrm{in}}\) and \(P_{\mathrm{out}}\) are the configured prices per million tokens.

### 3.4 State and persistence

The bandit loads state from `bandit_state.json`. If the file does not exist, it creates a state with zero runs and a uniform Beta(1, 1) prior for each arm. If some arm entries or fields are missing, defaults are added. After an outcome or manual feedback, the file is rewritten with an update timestamp.

Persisted per-arm fields include `alpha`, `beta`, `pulls`, `wins`, `avg_quality`, `avg_cost`, and `total_reward`, alongside a total run count. The file stores aggregates, not an experiment ledger: it does not retain each prompt, model response, execution mode, exact prices used at the time, or per-run token counts. Therefore it is not sufficient by itself to reconstruct an experiment or independently validate past outcomes.

## 4. Adaptive strategy selection: four arms

The arms are alternative prompt instructions rather than separate models, APIs, or learned policies.

| Arm | Name | Implemented behavior | Intended mechanism |
|---|---|---|---|
| `arm_1` | Ultra-Concise Zero-Shot | Requests an answer directly, retaining essential facts and removing greetings, filler, repetition, and disclaimers. | Reduce unnecessary response verbosity through a concise-answer instruction. |
| `arm_2` | Structured Key-Value | Requests compact `key:value` pairs, one fact per line, with minimal whitespace and no preamble or tables. | Encourage compact, information-dense structured output. |
| `arm_3` | Compressed Chain-of-Thought | Requests exactly three brief reasoning bullets (each under ten words), followed by one concise final sentence; it explicitly says not to include internal monologue. | Encourage a small visible rationale plus a short answer. The instruction is not enforced by output validation. |
| `arm_4` | Semantic Delta Summary | First removes blank and exact duplicate source lines, then asks for essential facts, decisions, and actionable outcomes. | Reduce repeated source material before asking the model to summarize. Deduplication is line-based and exact, not semantic. |

The prompt wording describes intended behavior, not a guarantee. There is no parser or validator that ensures an answer follows the requested format, and the model may return a longer answer or omit relevant information.

## 5. Bandit model and reward

### 5.1 Thompson-sampling selection

Each arm \(i\) has Beta parameters \(\alpha_i\) and \(\beta_i\), initialized to 1:

\[
\theta_i \sim \operatorname{Beta}(\alpha_i,\beta_i).
\]

On each selection, the program draws one random sample for every arm using NumPy’s Beta sampler and chooses the arm with the largest draw:

\[
i^\* = \arg\max_i \theta_i.
\]

This is the Thompson-sampling selection pattern. It balances exploration and exploitation: arms with uncertain posteriors can sometimes be selected, while arms whose accumulated posterior mass favors high rewards tend to be selected more often. The implementation is non-contextual: selection depends on stored arm parameters, not on prompt length, task category, language, user identity, or other request features.

### 5.2 Quality proxy

`score_output_quality` returns a value bounded to \([0,1]\). Its implemented score is a weighted combination:

\[
Q = 0.30L + 0.30S + 0.20R + 0.20K,
\]

where:

- \(L = \min(1,\text{word count}/90)\), rewarding longer responses up to 90 words;
- \(S\) is a structural heuristic starting at 0.5, with additions for the presence of listed formatting markers, an accepted final punctuation/character, and at least eight words, capped at 1;
- \(R\) is 0 if the output contains one of a fixed set of refusal-like phrases and 1 otherwise; and
- \(K\) is a task-goal keyword-match score. Task-goal tokens longer than two characters are matched as substrings in the output, with the hit count normalized against at most five goal tokens. If there are no usable task-goal tokens, the fallback is 0.8 for alphabetic output and 0 otherwise.

The function receives the prompt text, but its current keyword computation uses task-goal tokens; the prompt is not used to establish semantic correctness. The score does not compare the response against a reference answer, assess factuality, check instruction compliance comprehensively, or obtain human annotation. It should be described as a lexical/format/length proxy—not a validated measure of answer quality.

### 5.3 Economic reward

The reward computation first clamps quality to \([0,1]\) and floors actual and baseline cost at \(10^{-6}\) USD to avoid division by zero. Define:

\[
E = \frac{Q^2}{C}, \qquad
E_0 = \frac{0.85^2}{C_0}, \qquad
\rho = \frac{E}{E_0},
\]

where \(C\) is actual cost and \(C_0\) is estimated baseline cost. The normalized reward is:

\[
R_{\mathrm{norm}} = \frac{\rho}{1+\rho}.
\]

The final reward applies a low-quality multiplier:

\[
m(Q) =
\begin{cases}
1.0, & Q \geq 0.40,\\
0.60, & Q < 0.40,
\end{cases}
\qquad
r = \operatorname{clip}_{[0,1]}(m(Q)R_{\mathrm{norm}}).
\]

More precisely, the code multiplies \(R_{\mathrm{norm}}\) by 1.0 when \(Q \geq 0.40\), and by 0.60 otherwise, then clips the result to \([0,1]\). The benchmark uses a fixed reference quality of 0.85. Thus, reward rises with quality and falls with cost relative to the baseline, but the formula is a designed scalar objective, not a direct percentage of money saved.

### 5.4 Posterior updates and feedback

After an evaluated prompt, the chosen arm is updated with a fractional reward:

\[
\alpha_i \leftarrow \alpha_i + r,\qquad
\beta_i \leftarrow \beta_i + (1-r).
\]

This is a reward-weighted update to Beta parameters. It is not a conventional Bernoulli observation in which each outcome is strictly a binary success/failure; the interpretation is therefore best regarded as a fractional or heuristic Beta-posterior update.

Every 50 recorded runs, all arms’ \(\alpha\) and \(\beta\) values are multiplied by 0.99, with each floored at 1. This decay makes older evidence gradually less influential, though it also changes the posterior concentration and should be reported when describing the learning rule.

The single-prompt UI also offers thumbs-up and thumbs-down controls, which add reward 1 or 0 respectively to the selected arm’s parameters. Manual feedback does not increment the automated run count or `pulls`; the persisted `wins` field is incremented for either feedback value. In automated outcome recording, `wins` is also incremented for every recorded run, regardless of reward. Consequently, the displayed “Win Share” is effectively an arm allocation/pull share, not the percentage of trials that achieved a success criterion.

## 6. Baselines and batch modes

### 6.1 Baseline cost

The app compares optimized execution with a constructed baseline. In the single flow and batch flow, estimated baseline output tokens are approximately 1.30 times the observed or simulated completion-token count. Baseline input tokens are the original prompt’s token count. Baseline cost is calculated using the same configured per-token prices.

This is a modeled counterfactual, not a second run of the original prompt. The baseline assumes an output 30% larger than the measured output and does not actually submit the unoptimized prompt to Gemini. Therefore “cost savings” in the UI refer to savings relative to this constructed estimate, not a directly observed paired comparison.

The single-prompt token-saving percentage compares this baseline token estimate with the optimized prompt plus the actual generated output. In batch processing, per-row token savings use the same general 1.30 output multiplier. The batch-wide token reduction calculation, however, estimates generated tokens from total cost and the output price rather than summing actual response-token counts. This makes the aggregate batch percentage an indirect estimate and it is clipped to the range 0–100%.

### 6.2 Live execution

In live mode, each non-empty prompt is rewritten, sent to Gemini, and scored. The outcome is recorded against the arm that generated the prompt. If generation raises an exception, `safe_run_llm` reports an error. For batch runs, the caller substitutes a fallback response, estimated token count, zero cost, and quality 0.25, then continues and records this as an outcome. Because the reward computation floors zero cost, failed generations can receive an artificially favorable cost-efficiency term. This behavior is a material source of bias in bandit updates and should be addressed before using batch live-mode state as research evidence.

### 6.3 Simulation mode

Simulation mode does not call Gemini to generate response text. Instead, it:

- uses a fixed placeholder output;
- estimates generated tokens as at least 24 or approximately half the whitespace-delimited input word count;
- derives a synthetic quality score from raw token count, bounded approximately between 0.62 and 0.87; and
- estimates optimized cost from optimized prompt tokens and the synthetic output-token count.

It then records this synthetic outcome into the same persistent bandit state used by live mode. Simulation and live data are not separately tagged in `bandit_state.json`. A mixed history therefore cannot be reliably stratified after the fact. Simulation should be treated as a software/demo pathway, not evidence of Gemini answer quality or live inference savings.

## 7. Interface outputs and reports

The sidebar exposes total recorded runs and per-arm posterior parameters, allocation share, average heuristic quality, and quality-to-cost ratio. The interface includes a reset action that restores all arms to uniform priors and sets the run counter to zero.

For a single prompt, the app displays the quality proxy, normalized reward, model output, optimized prompt, estimated token/cost comparison, and a projected scale-cost calculator. The scale calculator extrapolates baseline cost over a selected token volume and estimates an efficiency gain from reward using a bounded linear mapping. This projection is a scenario calculation, not an observed large-scale deployment result.

For CSV batches, the report displays aggregate counts, token and cost estimates, mean heuristic quality, arm-level summaries, a bar chart of allocation shares, selected high-savings rows, and side-by-side prompt/output data. It can export a detailed CSV and a second CSV containing original and rewritten prompts. The generated report is useful for inspection but does not itself constitute a reproducible experiment record unless the input dataset, configuration, environment, state snapshot, and execution mode are archived separately.

## 8. Research interpretation, limitations, and threats to validity

The application demonstrates an end-to-end adaptive prompt-selection workflow, but several aspects constrain scientific claims:

1. **Quality construct validity:** The reward’s quality component is a heuristic dominated partly by response length and surface structure. It does not establish semantic preservation or correctness. A concise but wrong answer can score well; a correct short answer may be penalized by the length component.
2. **No paired baseline evaluation:** The original prompt is not run alongside the optimized prompt. Cost savings are compared to an estimated baseline with a fixed 1.30 output-token multiplier.
3. **Mixed execution modes:** Simulation outcomes are recorded in the same state as live outcomes, without per-run mode labels.
4. **Failure handling can bias learning:** Batch fallback values represent failed generation as zero cost and nonzero quality, which can create an anomalously high reward.
5. **Non-contextual and changing workload:** Arm selection ignores prompt/task features. Changes in prompt distributions can be confounded with arm performance; no per-task stratification or context logging is stored.
6. **No validation of generated format or semantic equivalence:** The requested formatting is not enforced, and the rewritten prompt is not checked for retained requirements before generation.
7. **Token-count fallback variability:** Token counting tries the Gemini API, then falls back to `tiktoken`’s `cl100k_base`, and finally whitespace word count. These fallback methods need not match the Gemini tokenizer. The code suppresses errors from the API-count attempt, so reports do not indicate which method produced each value.
8. **Pricing assumptions:** Costs depend on user-supplied prices in `secrets.json`. A paper must report the exact prices, currency, model identifier, and date/rate source used; the state file does not preserve historical pricing.
9. **State concurrency and provenance:** State is stored by direct JSON rewrite, with no transaction, locking, user isolation, or event history. Concurrent app sessions may overwrite updates, and aggregate state cannot reproduce individual decisions.
10. **Unpinned dependencies and provider defaults:** Requirements omit versions, and the code does not pin generation settings. Reproduction requires archiving actual package versions and relevant provider behavior/configuration.
11. **“Win share” semantics:** The displayed statistic is a selection share rather than a success rate. Naming it as a win metric in a paper would be misleading.
12. **Potential quality–cost tradeoff:** The prompt templates can change answer completeness, safety, and formatting. The score does not adequately measure these dimensions, so lower measured cost cannot be assumed to mean equal task utility.

The current state artifact reports 181 recorded runs, but it does not include execution-mode, prompt, or per-run outcome data. These aggregates should not be presented as a validated benchmark, as a controlled experiment, or as proof that any arm is generally superior.

## 9. Recommended experimental protocol for a research paper

To turn the prototype into a defensible empirical study:

1. **Define research questions and hypotheses.** For example, test whether adaptive arm selection reduces measured cost while maintaining a pre-specified quality non-inferiority margin.
2. **Create a fixed, documented test set.** Include diverse task categories and prompt lengths. Preserve the exact input prompts, task goals, and any expected answers or evaluation rubrics.
3. **Use paired comparisons.** For each test item, evaluate the unmodified prompt and each of the four rewritten prompts under identical model settings. Where generation is stochastic, repeat trials and report the settings and seed/control limitations.
4. **Replace or validate the quality proxy.** Use blinded human ratings, task-specific correctness metrics, or a separately validated evaluator. Report inter-rater agreement if human ratings are used. Keep automated heuristic scores as secondary measurements.
5. **Separate live and simulated experiments.** Never combine their observations in one posterior or one reported metric. Use simulation only for workflow testing.
6. **Make failures explicit.** Record API errors as failures or missing outcomes; do not score them as zero-cost successful executions. Report error counts and exclusions.
7. **Log per-run provenance.** Capture timestamp, arm, mode, original and optimized token counts, generated token count, cost and price configuration, model identifier, quality measurements, prompt identifiers, response status, and dependency versions. Protect sensitive prompts and credentials.
8. **Clarify the learning protocol.** Specify whether the bandit is reset between datasets, whether it sees prior observations, how manual feedback is handled, and whether the 0.99 decay every 50 runs is retained.
9. **Report uncertainty and baselines.** Compare against uniform random selection, a fixed best arm selected on a separate validation set, and no rewriting. Provide confidence intervals or bootstrap intervals for paired cost and quality differences.
10. **Measure the full objective.** Report input tokens, output tokens, actual provider cost, latency, task success/quality, and failure rate separately. Report the exact pricing snapshot and explain that estimated baseline cost is not an observed call unless a true paired baseline is run.
11. **Prevent leakage and selection bias.** Use disjoint development, validation, and test data. Do not select the best arm and report its performance on the same examples used to choose it without a held-out evaluation.
12. **Archive artifacts.** Publish a redacted configuration template, code revision, dependency lock or exact environment, test data where licensing permits, evaluation rubric, raw anonymized observations, and analysis scripts. Never publish `secrets.json` or an API key.

## 10. Conclusion

This project combines a Streamlit interface, Google Gemini inference, rule-based prompt rewrites, token/cost accounting, and a persistent four-arm Thompson-sampling selector. Its most important adaptive component is a lightweight bandit that chooses among fixed prompt templates and updates Beta parameters using a fractional cost-and-quality reward. Its batch workflow supports both live calls and synthetic simulation, and its UI exposes useful operational summaries and exports.

For research purposes, the application is a promising experimental prototype rather than a validated prompt-optimization benchmark. Its current quality score, estimated counterfactual baseline, mixed-mode persistence, and fallback-on-failure behavior require careful qualification. Strong claims about quality preservation, generalization, or real-world savings should be made only after the controlled, paired, and provenance-rich evaluation described above.
