# The Hidden Token Tax

**Same meaning. Different languages. Different input-token costs.**

A compact, reproducible portfolio benchmark investigating how tokenization changes across six languages and three tokenizers. Unlike comparisons of unrelated documents, this analysis pairs the translated sentences in NTREX-128 using shared line-aligned sentence IDs.

> The dashboard shows measured results only after the first successful benchmark run. Until then it displays a pending state.

## Research question

How many input tokens are required for aligned content in English, German, Turkish, Spanish, Modern Standard Arabic and Hindi, and how do the differences vary across tokenizer generations?

| Scope | Design |
|---|---|
| Source | NTREX-128 (newstest2019; line-aligned human translations) |
| Sample | Up to 1,000 common non-empty IDs, fixed seed 42 |
| Tokenizers | OpenAI cl100k_base, o200k_base, Qwen3-8B |
| Measurements | Up to 18,000 counts (6 translations × 3 tokenizers × 1,000 IDs) |
| Compute | CPU only; no LLM inference, weights or paid API |

## Reproduce

Use Python 3.11 or 3.12, Git and internet access to fetch public data and tokenizer files.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_benchmark.py
```

The first run resolves the dataset and Qwen tokenizer revision, records exact package versions, and saves the sampled IDs. Later runs reuse recorded revisions; explicitly use `--dataset-revision` and `--qwen-revision` to update them.

Outputs:
- `data/token_counts.csv`: one row per sentence ID, language and tokenizer, without source text.
- `data/summary.csv`: total, mean, median, P90, ratios and premium.
- `data/metadata.json`: exact source revisions, sample IDs and validation information.
- `figures/`: four generated comparison graphics.
- `docs/summary.json`: dashboard data, produced by the same script.

GitHub Actions runs the benchmark manually or on relevant updates and commits measured outputs after successful runs on main (if workflow write permissions allow). To enable the dashboard, select **Settings → Pages → Deploy from a branch → main → /docs**. Alternatively, run `python -m http.server 8000 --directory docs` locally.

## Metrics and cost scenarios

For each tokenizer, the token ratio is the sum of the target language's tokens divided by the sum across the aligned English translations. The premium is (ratio − 1) × 100%. Reduction compares cl100k_base and o200k_base total counts within one language.

The dashboard estimates input cost using a user-specified rate per million tokens, number of requests, and expected English input tokens per request. This is a normalized scenario, not an actual API invoice.

## Method and limitations

Join NTREX-128 text files by line-aligned sentence ID, validate equal file lengths; keep only shared, nonempty translations, sample without replacement with a fixed seed. Count original text with the three tokenizers without special tokens or chat templates. Validate unique measurements and balanced samples. Only token counts are compared. Translation length, domain, morphology and vocabulary all affect the results. Translated news benchmark text is not representative of every real-world user request; no conclusions about model quality, latency, actual billing, free-tier usage, or output-token cost are warranted. The measured corpus ratios are descriptive, not universal constants.

## Sources and attribution

- [NTREX-128 dataset and documentation](https://github.com/MicrosoftTranslator/NTREX), Microsoft Translator, CC BY-SA 4.0. Human-translated references for WMT19 newstest2019. Source text is downloaded at runtime and not redistributed here.
- Federmann, Kocmi and Xin (2022), [NTREX-128 – News Test References for MT Evaluation of 128 Languages](https://aclanthology.org/2022.sumeval-1.4/).
- Barrault et al. (2019), [Findings of the 2019 Conference on Machine Translation](https://aclanthology.org/W19-5301/).
- [OpenAI tiktoken](https://github.com/openai/tiktoken), MIT; [model-to-encoding mapping](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py).
- [Qwen3-8B tokenizer](https://huggingface.co/Qwen/Qwen3-8B), Apache 2.0. Only the tokenizer artifact is fetched.
- Petrov et al. (2023), [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425).
- Ahia et al. (2023), [Do All Languages Cost the Same?](https://arxiv.org/abs/2305.13707).
- Inspiration: [nazmul284/tokenizer-cost-benchmark](https://github.com/nazmul284/tokenizer-cost-benchmark). This project implements a separate sentence-aligned analysis.

The original code is MIT-licensed. The NTREX-128 source data remains licensed under CC BY-SA 4.0; third-party tokenizer licenses remain unchanged.
