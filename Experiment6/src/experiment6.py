# -*- coding: utf-8 -*-
"""
实验六：改进针对大模型生成代码的代码审查

在实验五基础上，通过上下文增强和 Prompt 优化，
提升 AI 生成代码的 Merge Prediction 和 Review Comment Generation 性能。
"""
import os, sys, json, time, warnings, re
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import urllib3
urllib3.disable_warnings()

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from openai import OpenAI

warnings.filterwarnings("ignore")

script_dir = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(script_dir, "output", "pr_data_all.csv")
DATA_JSON = os.path.join(script_dir, "output", "pr_data_all.json")
OUTPUT_DIR = os.path.join(script_dir, "exp6_output")
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

# LLM API
API_KEY = "sk-ws-H.EMRDLHR.98f7.MEQCIF6NQfUBQm7tghYhRNM8EJfaqDsGHuvIyHOU_FgNRwpkAiAXJDGlKgB45tUeXEkrXlUe_tWV2XoW3UHXFiVVuSI6MQ"
BASE_URL = "https://llm-pwvq3rwrbgmqbsjz.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ============================================================
# 1. 数据加载
# ============================================================
print("\n" + "=" * 60)
print("实验六：改进针对大模型生成代码的代码审查")
print("=" * 60)

df = pd.read_csv(DATA_CSV)
df_ai = df[df["is_ai_generated"] == 1].reset_index(drop=True)

with open(DATA_JSON, encoding="utf-8") as f:
    raw = json.load(f)
diff_map = {r["pr_id"]: r.get("diff_text", "") for r in raw}
review_map = {}
commit_map = {}
for r in raw:
    pid = r["pr_id"]
    cmts = r.get("review_comments", [])
    if cmts and isinstance(cmts, list) and len(cmts) > 0:
        review_map[pid] = cmts[0].get("body", "") if isinstance(cmts[0], dict) else str(cmts[0])
    msgs = r.get("commit_messages", [])
    if msgs:
        commit_map[pid] = " | ".join(str(m) for m in msgs[:3])

# 只保留有 diff_text 的有效 PR
df_ai_valid = df_ai[df_ai["pr_id"].isin([r["pr_id"] for r in raw if r.get("diff_text", "").strip()])].reset_index(drop=True)
print(f"AI 代码总数: {len(df_ai)}, 有 diff_text: {len(df_ai_valid)}")

ai_merged = df_ai_valid[df_ai_valid["merged"] == 1][:25]
ai_unmerged = df_ai_valid[df_ai_valid["merged"] == 0][:25]
ai_test = pd.concat([ai_merged, ai_unmerged]).reset_index(drop=True)
print(f"AI 测试集: {len(ai_test)} 条 (Merge={ai_test['merged'].sum()})")

# ============================================================
# 2. 上下文增强构建
# ============================================================
print("\n" + "=" * 60)
print("步骤二：构建增强上下文")
print("=" * 60)

def build_enhanced_context(row, context_type):
    """构建不同粒度的增强上下文（仅使用PR提交时可用的特征）"""
    diff = diff_map.get(row["pr_id"], "")[:1500]
    # 仅包含PR提交时已知的信息：无reviewer_count/review_comment_count
    stats = (f"Files changed: {row['changed_file_count']}, "
             f"+{row['additions']} -{row['deletions']}")
    labels_raw = str(row.get("labels", ""))
    all_labels = [l.strip() for l in labels_raw.split(",") if l.strip()]
    # 仅保留PR提交时可用的标签（size标签由diff自动计算，kind标签由提交者设置）
    creation_labels = []
    for lbl in all_labels:
        if lbl in ("size/XS","size/S","size/M","size/L","size/XL","size/XXL",
                   "kind/bug","kind/cleanup","kind/feature","kind/api-change",
                   "kind/deprecation","kind/documentation","release-note","release-note-none",
                   "cncf-cla: yes"):
            creation_labels.append(lbl)
    # 提取可能的 Issue 引用
    body = str(row.get("body", ""))
    issue_refs = re.findall(r'(?:fix(?:es)?|close(?:s)?|resolve(?:s)?)\s+#(\d+)', body, re.I)
    issue_str = f"References Issue: #{', #'.join(issue_refs)}" if issue_refs else ""

    contexts = {
        "diff+pr": (
            f"PR Title: {row['title']}\n"
            f"Description: {body[:300]}\n{stats}\n\nDiff:\n{diff}"
        ),
        "repository": (
            f"Repository: {row.get('repo', 'unknown')}\n"
            f"PR Title: {row['title']}\n"
            f"Author: {row.get('author', 'unknown')}\n"
            f"Description: {body[:400]}\n"
            f"Commit Messages: {commit_map.get(row['pr_id'], '(none)')}\n"
            f"{stats}\n"
            f"Labels: {', '.join(creation_labels[:10]) if creation_labels else '(none at creation)'}\n"
            f"{issue_str}\n\nDiff:\n{diff}"
        ),
        "full": (
            f"Repository: {row.get('repo', 'unknown')}\n"
            f"PR #{row['pr_id']} by {row.get('author', 'unknown')}\n"
            f"Title: {row['title']}\n"
            f"Description: {body[:500]}\n"
            f"Commits: {commit_map.get(row['pr_id'], '(none)')}\n"
            f"{stats}\n"
            f"Labels: {', '.join(creation_labels[:10]) if creation_labels else '(none at creation)'}\n"
            f"{issue_str}\n"
            f"Diff ({len(diff)} chars):\n{diff}"
        ),
    }
    return contexts.get(context_type, contexts["diff+pr"])

# 打印样例
s = ai_test.iloc[0]
print(f"\n[样例] PR#{s['pr_id']} - {s['title']}")
print("\n--- enriched context (前300字符) ---")
print(build_enhanced_context(s, "enriched")[:300])

# ============================================================
# 3. Prompt 设计
# ============================================================
print("\n" + "=" * 60)
print("步骤三：Prompt 设计")
print("=" * 60)

SYSTEM_PROMPTS = {
    "standard": "You are a code review assistant.",
    "role_based": "You are a senior Kubernetes maintainer with 10+ years of experience. You are known for making sound merge decisions based on code quality, risk assessment, and project impact.",
}

USER_PROMPTS = {
    "zero_shot": (
        "Analyze this Pull Request and decide if it will be MERGED.\n\n"
        "{context}\n\n"
        "Output: <decision>MERGE</decision> or <decision>NOT_MERGE</decision>"
    ),
    "few_shot": (
        "Here are examples of AI-generated PRs and their merge outcomes:\n\n"
        "Example 1 (MERGED): small bug fix, 1 file, +5 -3, clear description, references an issue."
        " Reason: focused, well-motivated, low risk.\n\n"
        "Example 2 (NOT_MERGED): large refactor, 12 files, +450 -200, no tests, vague description."
        " Reason: too broad, no tests, unclear motivation.\n\n"
        "Example 3 (MERGED): feature addition, 3 files, +80 -15, includes tests, follows existing patterns."
        " Reason: well-structured, tested, fits project.\n\n"
        "Now analyze this PR:\n\n{context}\n\n"
        "Output: <decision>MERGE</decision> or <decision>NOT_MERGE</decision>"
    ),
    "role_based": (
        "As a senior maintainer, evaluate this PR for merge.\n\n"
        "{context}\n\n"
        "Consider: code quality, scope, risk, test coverage, project fit.\n"
        "Output: <decision>MERGE</decision> or <decision>NOT_MERGE</decision>"
    ),
    "self_reflection": (
        "Analyze this Pull Request step by step.\n\n"
        "{context}\n\n"
        "Step 1 - Initial assessment: Is the change well-motivated and well-implemented?\n"
        "Step 2 - Self-critique: What might I have missed? Are there risks?\n"
        "Step 3 - Final decision (based on full analysis):\n"
        "<decision>MERGE</decision> or <decision>NOT_MERGE</decision>"
    ),
    "cot": (
        "Let's analyze this PR step by step.\n\n"
        "{context}\n\n"
        "Step 1 - Scope: How many files? Is this focused?\n"
        "Step 2 - Risk: What could go wrong?\n"
        "Step 3 - Quality: Is the code clean and well-tested?\n"
        "Step 4 - Value: Does this address a real need?\n"
        "Step 5 - Decision:\n"
        "<decision>MERGE</decision> or <decision>NOT_MERGE</decision>"
    ),
}

# ============================================================
# 4. LLM 推理
# ============================================================
print("\n" + "=" * 60)
print("步骤四：模型推理 (glm-5)")
print("=" * 60)

def call_llm(messages, max_tok=300):
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model="glm-5", messages=messages,
            temperature=0.1, max_tokens=max_tok, timeout=60)
        choices = getattr(resp, "choices", None)
        if choices and len(choices) > 0:
            content = getattr(choices[0].message, "content", None)
            return content or "(empty)", time.time() - t0
        return "(empty)", time.time() - t0
    except Exception as e:
        return f"[ERROR] {str(e)[:60]}", time.time() - t0

def parse_decision(resp):
    if not resp: return 0
    r = resp.upper()
    m = re.search(r"<decision>(.*?)</decision>", r)
    if m: return 0 if "NOT" in m.group(1) else 1
    if re.search(r"\bNOT_?MERGE\b", r): return 0
    if re.search(r"\bMERGE\b", r) or re.search(r"\bAPPROV", r): return 1
    return 0

def run_eval(test_df, system_key, user_key, context_type, label=""):
    sys_prompt = SYSTEM_PROMPTS.get(system_key, SYSTEM_PROMPTS["standard"])
    user_template = USER_PROMPTS.get(user_key, USER_PROMPTS["zero_shot"])
    results, times = [], []
    debugged = False
    for i, (_, row) in enumerate(test_df.iterrows()):
        ctx = build_enhanced_context(row, context_type)
        max_tok = 500 if user_key in ("self_reflection", "cot", "role_based") else 200
        resp, t = call_llm([
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_template.format(context=ctx)},
        ], max_tok=max_tok)
        times.append(t)
        pred = parse_decision(resp)
        if not debugged:
            print(f"\n[DEBUG] {label} PR#{row['pr_id']} 真实={'MERGE' if row['merged'] else 'NOT_MERGE'}")
            print(f"  Raw前120字: {str(resp)[:120]}")
            print(f"  预测: {'MERGE' if pred else 'NOT_MERGE'}")
            debugged = True
        results.append({"true": row["merged"], "pred": pred})
        if (i+1) % 20 == 0:
            a = sum(1 for r in results if r["true"]==r["pred"])/len(results)
            print(f"  [{i+1}/{len(test_df)}] Acc={a:.3f}")
    yt = [r["true"] for r in results]
    yp = [r["pred"] for r in results]
    return {
        "accuracy": accuracy_score(yt, yp),
        "precision": precision_score(yt, yp, zero_division=0),
        "recall": recall_score(yt, yp, zero_division=0),
        "f1": f1_score(yt, yp, zero_division=0),
        "avg_time": sum(times)/len(times),
        "config": f"{system_key}+{user_key}+{context_type}",
    }

# 运行实验六各配置
configs = [
    # 上下文对比（same prompt）
    ("standard", "zero_shot", "diff+pr",    "diff+pr"),
    ("standard", "zero_shot", "repository", "repo_ctx"),
    ("standard", "zero_shot", "full",       "full_ctx"),
    # Prompt 对比（same context: repository）
    ("standard", "few_shot",     "repository", "few_shot"),
    ("role_based", "role_based", "repository", "role"),
    ("standard", "cot",          "repository", "cot"),
    ("standard", "self_reflection", "repository", "reflection"),
]

exp6_results = []
for sys_k, usr_k, ctx, lbl in configs:
    print(f"\n--- {lbl} ---")
    r = run_eval(ai_test, sys_k, usr_k, ctx, lbl)
    exp6_results.append(r)
    print(f"  Acc={r['accuracy']:.3f} Prec={r['precision']:.3f} Rec={r['recall']:.3f} F1={r['f1']:.3f} Time={r['avg_time']:.1f}s")

# ============================================================
# 5. 对比分析（实验五 vs 实验六）
# ============================================================
print("\n" + "=" * 60)
print("步骤五：与实验五对比分析")
print("=" * 60)

# 使用本实验的 zero-shot+diff+pr 作为新基线（与实验五配置一致）
baseline = next(r for r in exp6_results if r["config"] == "standard+zero_shot+diff+pr")

print(f"\n  {'配置':25s} {'Acc':>6s} {'F1':>6s} {'Time':>6s} {'ΔF1':>6s}")
print("  " + "-" * 55)
print(f"  {'baseline (diff+pr)':25s} {baseline['accuracy']:6.3f} {baseline['f1']:6.3f} {'-':>6s} {'-':>6s}")
for r in exp6_results:
    df1 = r['f1'] - baseline['f1']
    if r['config'] == baseline['config']: continue
    print(f"  {r['config']:25s} {r['accuracy']:6.3f} {r['f1']:6.3f} {r['avg_time']:5.1f}s {df1:+5.3f}")

# 可视化
fig, ax = plt.subplots(figsize=(12, 6))
all_results = [baseline] + [r for r in exp6_results if r['config'] != baseline['config']]
labels = [r["config"].replace("+","\n") for r in all_results]
all_f1 = [r["f1"] for r in all_results]
all_acc = [r["accuracy"] for r in all_results]

x = np.arange(len(labels))
w = 0.3
ax.bar(x - w/2, all_acc, w, label="Accuracy", color="#339af0", alpha=0.8)
ax.bar(x + w/2, all_f1, w, label="F1 Score", color="#f59f00", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8, rotation=20)
ax.set_ylabel("Score")
ax.set_title("实验六 vs 实验五：AI生成代码 Merge Prediction 性能对比")
ax.legend()
ax.set_ylim(0, 1)
for i, (acc, f1) in enumerate(zip(all_acc, all_f1)):
    ax.annotate(f"{f1:.3f}", (i, f1+0.02), ha="center", fontsize=7)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/exp6_vs_exp5.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  [OK] exp6_vs_exp5.png")

# ============================================================
# 6. Review Comment Generation
# ============================================================
print("\n" + "=" * 60)
print("步骤六：Review Comment Generation（增强上下文）")
print("=" * 60)

review_comment_map = {}
for r in raw:
    cmts = r.get("review_comments", [])
    if cmts and isinstance(cmts, list) and len(cmts) > 0:
        review_comment_map[r["pr_id"]] = cmts[0].get("body", "") if isinstance(cmts[0], dict) else str(cmts[0])

def compute_bleu(preds, refs):
    m, t = 0, 0
    for p, r in zip(preds, refs):
        pt = p.split()
        if not pt: continue
        m += sum(1 for w in pt if w in r.split())
        t += len(pt)
    return m / max(t, 1)

def compute_rouge_l(preds, refs):
    def lcs(x, y):
        dp = [[0]*(len(y)+1) for _ in range(len(x)+1)]
        for i in range(len(x)):
            for j in range(len(y)):
                dp[i+1][j+1] = dp[i][j]+1 if x[i]==y[j] else max(dp[i][j+1], dp[i+1][j])
        return dp[len(x)][len(y)]
    scores = []
    for p, r in zip(preds, refs):
        if not r: continue
        scores.append(lcs(p.split(), r.split()) / max(len(r.split()), 1))
    return sum(scores)/len(scores) if scores else 0

gen_texts_enriched, ref_texts = [], []
gen_texts_basic = []

for _, row in ai_test.iterrows():
    if len(gen_texts_enriched) >= 10: break
    ref = review_comment_map.get(row["pr_id"], "")
    if not ref or len(ref) < 10: continue
    diff = diff_map.get(row["pr_id"], "")[:800]
    if not diff: continue

    # 基本上下文
    ctx_basic = (f"PR Title: {row['title']}\nDiff:\n{diff}")
    # 增强上下文
    ctx_rich = build_enhanced_context(row, "full")[:800]

    def gen_review(ctx):
        try:
            resp = client.chat.completions.create(
                model="glm-5",
                messages=[{"role":"system","content":"You are a code reviewer."},
                          {"role":"user","content":f"Review these changes:\n{ctx}\n\nReview:"}],
                temperature=0.3, max_tokens=150, timeout=60)
            c = getattr(resp.choices[0].message, "content", "") if resp.choices else ""
            return c[:200]
        except: return ""

    gen_texts_basic.append(gen_review(ctx_basic))
    gen_texts_enriched.append(gen_review(ctx_rich))
    ref_texts.append(ref[:200])

if len(gen_texts_enriched) >= 3:
    bleu_basic = compute_bleu(gen_texts_basic, ref_texts)
    rouge_basic = compute_rouge_l(gen_texts_basic, ref_texts)
    bleu_enriched = compute_bleu(gen_texts_enriched, ref_texts)
    rouge_enriched = compute_rouge_l(gen_texts_enriched, ref_texts)
    print(f"\n  基本上下文: BLEU-1={bleu_basic:.4f} ROUGE-L={rouge_basic:.4f}")
    print(f"  增强上下文: BLEU-1={bleu_enriched:.4f} ROUGE-L={rouge_enriched:.4f}")
    print(f"  样本数: {len(ref_texts)} 条")
else:
    print("  [SKIP] RCG 数据不足")

# 汇总
print("\n" + "=" * 60)
print("实验结果汇总")
print("=" * 60)
best = max(exp6_results, key=lambda r: r['f1'])
print(f"\n  最佳 MP 配置: {best['config']}")
print(f"  最佳 F1: {best['f1']:.3f}")
imp = best['f1'] - baseline['f1']
print(f"  相对基线提升: {imp:+.3f}")
print(f"\n✅ 实验六完成！输出: {OUTPUT_DIR}")
