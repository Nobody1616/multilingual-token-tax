"""Reproduce a paired multilingual input-token benchmark (no model inference)."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata as im
import json
from pathlib import Path
import random
import statistics
import hashlib
import re
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATASET = "MicrosoftTranslator/NTREX"
DATASET_URL = "https://github.com/MicrosoftTranslator/NTREX"
DATASET_FILES = {"eng_Latn":"newstest2019-src.eng.txt", "deu_Latn":"newstest2019-ref.deu.txt",
                 "tur_Latn":"newstest2019-ref.tur.txt", "spa_Latn":"newstest2019-ref.spa.txt",
                 "arb_Arab":"newstest2019-ref.arb.txt", "hin_Deva":"newstest2019-ref.hin.txt"}
QWEN = "Qwen/Qwen3-8B"
LANGS = {
    "eng_Latn": "English", "deu_Latn": "German", "tur_Latn": "Turkish",
    "spa_Latn": "Spanish", "arb_Arab": "Arabic", "hin_Deva": "Hindi",
}
TOKENIZERS = ("cl100k_base", "o200k_base", "Qwen3-8B")
SEED = 42

def read_aligned_text(raw):
    # The source explicitly uses line-aligned human translations. Preserve each
    # line position, including blank lines, so no translation can shift IDs.
    lines = raw.decode("utf-8-sig").splitlines()
    return {str(i+1): text for i, text in enumerate(lines)}

def download_corpus(revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Dataset revision must be a full Git commit SHA")
    corpora, hashes = {}, {}
    for code, filename in DATASET_FILES.items():
        url = f"https://raw.githubusercontent.com/{DATASET}/{revision}/NTREX-128/{filename}"
        with urlopen(url, timeout=45) as response:
            raw = response.read()
        corpora[code] = read_aligned_text(raw)
        hashes[code] = hashlib.sha256(raw).hexdigest()
    if len({len(c) for c in corpora.values()}) != 1:
        raise ValueError("NTREX language files do not have the same line count")
    return corpora, hashes

def resolve_dataset_revision():
    output = subprocess.check_output(["git","ls-remote",DATASET_URL+".git","refs/heads/main"],
                                     text=True,timeout=45)
    revision = output.split()[0]
    if not re.fullmatch(r"[0-9a-f]{40}",revision):
        raise RuntimeError("Unable to resolve NTREX-128 Git revision")
    return revision

def sample_ids(corpora, n, seed=SEED):
    common = set.intersection(*(set(c) for c in corpora.values()))
    eligible = sorted((i for i in common if all(c[i].strip() for c in corpora.values())), key=int)
    if not eligible:
        raise ValueError("No shared non-empty sentence IDs")
    selected = sorted(random.Random(seed).sample(eligible, min(n, len(eligible))))
    return selected, len(eligible)

def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered)-1) * q
    lo = int(position)
    hi = min(lo+1, len(ordered)-1)
    return ordered[lo] + (position-lo)*(ordered[hi]-ordered[lo])

def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["tokenizer"], row["language"])
        groups.setdefault(key, []).append(row["tokens"])
    output = []
    for (tokenizer, language), counts in groups.items():
        if any(c <= 0 for c in counts):
            raise ValueError("Token counts must be positive")
        english = groups[(tokenizer, "English")]
        if len(english) != len(counts):
            raise ValueError("Unbalanced samples")
        ratio = sum(counts)/sum(english)
        output.append({
            "tokenizer": tokenizer, "language": language,
            "n": len(counts), "total_tokens": sum(counts),
            "mean_tokens": statistics.mean(counts),
            "median_tokens": statistics.median(counts),
            "p90_tokens": percentile(counts, .9),
            "token_ratio": ratio, "token_premium_pct": (ratio-1)*100,
        })
    return output

def reductions(summary):
    values = {(r["tokenizer"], r["language"]):r["total_tokens"] for r in summary}
    return [{"language":l, "reduction_pct":100*(1-values[("o200k_base",l)]/values[("cl100k_base",l)])}
            for l in LANGS.values()]

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

def plot_results(summary, reduction, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor":"#f7f8fb","axes.facecolor":"#f7f8fb","axes.spines.top":False,
                         "axes.spines.right":False,"font.size":11,"text.color":"#172739",
                         "axes.labelcolor":"#172739","xtick.color":"#172739","ytick.color":"#172739"})
    colors = ["#65748b","#087f8c","#d17b38"]
    langs = list(LANGS.values())
    names = list(TOKENIZERS)
    by = {(r["tokenizer"],r["language"]):r for r in summary}
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10,5.4))
    for i, t in enumerate(names):
        ax.bar([j+(i-1)*.24 for j in range(len(langs))],
               [by[t,l]["token_ratio"] for l in langs], .23, label=t, color=colors[i])
    ax.axhline(1, linestyle="--", linewidth=1, color="#172739")
    ax.set_xticks(range(len(langs)),langs)
    ax.set_ylabel("Token ratio (English = 1.0)")
    ax.set_title("Same aligned content, different input token counts", loc="left", weight="bold")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out/"language_comparison.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    for i,t in enumerate(names):
        ax.bar([j+(i-1)*.24 for j in range(len(langs))],
               [by[t,l]["mean_tokens"] for l in langs], .23, label=t, color=colors[i])
    ax.set_xticks(range(len(langs)),langs); ax.set_ylabel("Mean input tokens per sentence")
    ax.set_title("Absolute token consumption by tokenizer",loc="left",weight="bold")
    ax.legend(frameon=False,ncol=3); fig.tight_layout()
    fig.savefig(out/"tokenizer_comparison.png",dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    counts = [[r["tokens"] for r in rows if r["tokenizer"]=="o200k_base" and r["language"]==l] for l in langs]
    bp = ax.boxplot(counts, patch_artist=True)
    for patch in bp["boxes"]: patch.set_facecolor("#8cc6c9")
    ax.set_xticks(range(1,len(langs)+1),langs)
    ax.set_ylabel("Input tokens per sentence"); ax.set_title("Distribution of token counts · o200k_base",loc="left",weight="bold")
    fig.tight_layout(); fig.savefig(out/"token_distribution.png",dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    vals = [r["reduction_pct"] for r in reduction]
    ax.barh(langs,vals,color=["#087f8c" if v>=0 else "#d17b38" for v in vals])
    ax.axvline(0,color="#172739",linewidth=1); ax.invert_yaxis()
    ax.set_xlabel("Reduction in total input tokens (%)"); ax.set_title("From cl100k_base to o200k_base",loc="left",weight="bold")
    fig.tight_layout(); fig.savefig(out/"token_reduction.png",dpi=170); plt.close(fig)

def run(n, dataset_revision=None, qwen_revision=None):
    from huggingface_hub import HfApi, hf_hub_download
    from tokenizers import Tokenizer
    import tiktoken
    api = HfApi()
    meta_path = ROOT/"data"/"metadata.json"
    previous = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    ds_sha = dataset_revision or previous.get("dataset_revision") or resolve_dataset_revision()
    qwen_sha = api.model_info(QWEN, revision=qwen_revision or previous.get("qwen_revision") or "main").sha
    if not ds_sha or not qwen_sha:
        raise RuntimeError("Unable to resolve pinned source revisions")
    corpora, source_hashes = download_corpus(ds_sha)
    ids, eligible = sample_ids(corpora,n)
    qwen = Tokenizer.from_file(hf_hub_download(QWEN,"tokenizer.json",revision=qwen_sha))
    cl = tiktoken.get_encoding("cl100k_base")
    o = tiktoken.get_encoding("o200k_base")
    counters = {"cl100k_base":lambda s:len(cl.encode_ordinary(s)),
                "o200k_base":lambda s:len(o.encode_ordinary(s)),
                "Qwen3-8B":lambda s:len(qwen.encode(s,add_special_tokens=False).ids)}
    rows = []
    for sid in ids:
        for code, name in LANGS.items():
            original = corpora[code][sid]
            for t, count in counters.items():
                rows.append({"sentence_id":sid,"language":name,"language_code":code,"tokenizer":t,
                             "tokens":count(original),"characters":len(original)})
    expected = len(ids)*len(LANGS)*len(TOKENIZERS)
    if len(rows) != expected or len({(r["sentence_id"],r["language_code"],r["tokenizer"]) for r in rows}) != expected:
        raise RuntimeError("Invalid measurement matrix")
    summary = summarize(rows)
    reduction = reductions(summary)
    metadata = {"dataset":DATASET,"dataset_revision":ds_sha,"split":"NTREX-128/newstest2019",
                "source_file_sha256":source_hashes,
                "qwen_model":QWEN,"qwen_revision":qwen_sha,
                "seed":SEED,"requested_sample_size":n,"sample_size":len(ids),"eligible_shared_ids":eligible,
                "language_count":len(LANGS),"tokenizer_count":len(TOKENIZERS),"measurements":len(rows),
                "sample_ids":ids,"source_row_counts":{k:len(v) for k,v in corpora.items()},
                "packages":{p:im.version(p) for p in ["tiktoken","tokenizers","huggingface_hub","matplotlib"]},
                "generated_utc":datetime.now(timezone.utc).isoformat(),
                "validation":"All selected IDs present; unique positive token counts; balanced language samples."}
    payload = {"status":"measured","metadata":metadata,"summary":summary,"reductions":reduction}
    plot_results(summary,reduction,rows)
    write_csv(ROOT/"data"/"token_counts.csv",rows)
    write_csv(ROOT/"data"/"summary.csv",summary)
    write_json(meta_path,metadata)
    write_json(ROOT/"data"/"summary.json",payload)
    write_json(ROOT/"docs"/"summary.json",payload)
    write_csv(ROOT/"docs"/"summary.csv",summary)
    print(f"Measured {len(rows):,} token counts for {len(ids):,} aligned sentence IDs.")
    for name in TOKENIZERS:
        largest = max((r for r in summary if r["tokenizer"]==name),key=lambda r:r["token_ratio"])
        print(f"{name}: highest observed ratio {largest['language']} {largest['token_ratio']:.2f}x English")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size",type=int,default=1000)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--qwen-revision")
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("sample-size must be positive")
    run(args.sample_size,args.dataset_revision,args.qwen_revision)
