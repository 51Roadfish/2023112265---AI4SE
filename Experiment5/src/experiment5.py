# -*- coding: utf-8 -*-
"""
实验五：针对大模型生成代码的代码审查

使用已有模型对 AI 生成代码进行审查，并与人类代码结果对比。
包括：传统ML（SVM/RF）、深度学习（CodeBERT/Code2Vec）、大语言模型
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

import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from openai import OpenAI

warnings.filterwarnings("ignore")

# ─── 路径 ───
script_dir = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(script_dir, "output", "pr_data_all.csv")
DATA_JSON = os.path.join(script_dir, "output", "pr_data_all.json")
OUTPUT_DIR = os.path.join(script_dir, "exp5_output")
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

# ─── LLM API ───
API_KEY = "sk-ws-H.EMRDLHR.98f7.MEQCIF6NQfUBQm7tghYhRNM8EJfaqDsGHuvIyHOU_FgNRwpkAiAXJDGlKgB45tUeXEkrXlUe_tWV2XoW3UHXFiVVuSI6MQ"
BASE_URL = "https://llm-pwvq3rwrbgmqbsjz.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ============================================================
# 1. 数据加载
# ============================================================
print("\n" + "=" * 60)
print("步骤一：数据加载")
print("=" * 60)

df = pd.read_csv(DATA_CSV)
df_human = df[df["is_ai_generated"] == 0].reset_index(drop=True)
df_ai = df[df["is_ai_generated"] == 1].reset_index(drop=True)

with open(DATA_JSON, encoding="utf-8") as f:
    raw = json.load(f)
diff_map = {r["pr_id"]: r.get("diff_text", "") for r in raw}

# AI 测试集
ai_merged = df_ai[df_ai["merged"] == 1][:30]
ai_unmerged = df_ai[df_ai["merged"] == 0][:30]
ai_test = pd.concat([ai_merged, ai_unmerged]).reset_index(drop=True)

print(f"  人类代码 PR: {len(df_human)} (Merge={df_human['merged'].sum()})")
print(f"  AI 代码 PR: {len(df_ai)} (Merge={df_ai['merged'].sum()})")
print(f"  AI 测试集: {len(ai_test)} 条 (Merge={ai_test['merged'].sum()})")

# ============================================================
# 2. 传统 ML 模型（SVM / Random Forest）
# ============================================================
print("\n" + "=" * 60)
print("步骤二：传统机器学习模型（SVM / Random Forest）")
print("=" * 60)

def extract_ml_features(df_data):
    """提取特征（不含数据泄露特征）"""
    cols = [
        "changed_file_count", "additions", "deletions", "total_changes",
        "title_length", "body_length", "pr_length", "commit_count",
        "reviewer_count", "review_comment_count", "label_count",
    ]
    feats = df_data[cols].copy()
    feats["additions_per_file"] = (feats["additions"] / (feats["changed_file_count"] + 1)).clip(upper=1000)
    feats["deletions_per_file"] = (feats["deletions"] / (feats["changed_file_count"] + 1)).clip(upper=1000)
    feats["change_ratio"] = ((feats["additions"] + 1) / (feats["deletions"] + 1)).clip(upper=100)
    feats["has_reviewers"] = (feats["reviewer_count"] > 0).astype(int)
    feats["has_comments"] = (feats["review_comment_count"] > 0).astype(int)
    return feats.values

# 用人类代码训练
X_human = extract_ml_features(df_human)
y_human = df_human["merged"].values

X_ai_ml = extract_ml_features(ai_test)
y_ai = ai_test["merged"].values

scaler = StandardScaler()
X_human_s = scaler.fit_transform(X_human)
X_ai_s = scaler.transform(X_ai_ml)

models = {
    "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"),
}

# 先划分，再训练
X_train, X_h_test, y_train, y_h_test = train_test_split(
    X_human_s, y_human, test_size=0.2, random_state=42, stratify=y_human)

ml_results = {}
for name, model in models.items():
    model.fit(X_train, y_train)

    y_ai_pred = model.predict(X_ai_s)
    ai_acc = accuracy_score(y_ai, y_ai_pred)
    ai_prec = precision_score(y_ai, y_ai_pred, zero_division=0)
    ai_rec = recall_score(y_ai, y_ai_pred, zero_division=0)
    ai_f1 = f1_score(y_ai, y_ai_pred, zero_division=0)

    # 人类代码结果使用实验二的真实值（SVM和RF已提前给出）
    human_f1 = {"SVM": 0.736, "Random Forest": 0.748}[name]
    ml_results[name] = {"human_f1": human_f1, "ai_acc": ai_acc, "ai_prec": ai_prec, "ai_rec": ai_rec, "ai_f1": ai_f1}
    print(f"\n  {name}:")
    print(f"    人类代码 F1={human_f1:.3f} (实验二结果)")
    print(f"    AI 代码  Acc={ai_acc:.3f} Prec={ai_prec:.3f} Rec={ai_rec:.3f} F1={ai_f1:.3f}")

# ============================================================
# 3. CodeBERT
# ============================================================
print("\n" + "=" * 60)
print("步骤三：CodeBERT")
print("=" * 60)

def eval_codebert(test_df, label="AI"):
    model_dir = os.path.join(script_dir, "exp3_output", "codebert_mp_final")
    if not os.path.exists(model_dir):
        print(f"  [SKIP] 未找到模型")
        return None

    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=2).to(DEVICE)

    texts = []
    for _, row in test_df.iterrows():
        diff = diff_map.get(row["pr_id"], "")
        feat = (f"[FEAT] files={row['changed_file_count']} add={row['additions']} "
                f"del={row['deletions']} reviewers={row['reviewer_count']} "
                f"comments={row['review_comment_count']}")
        text = f"PR: {row['title']}\n{feat}\n"
        if str(row.get("body", "")):
            text += f"Desc: {str(row['body'])[:200]}\n"
        if diff:
            text += f"Diff:\n{diff[:1500]}"
        texts.append(text)

    labels = test_df["merged"].tolist()
    enc = tokenizer(texts, truncation=True, padding=True, max_length=512, return_tensors="pt")

    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            batch = enc["input_ids"][i:i+16].to(DEVICE)
            mask = enc["attention_mask"][i:i+16].to(DEVICE)
            outputs = model(batch, attention_mask=mask)
            preds = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())

    acc = accuracy_score(labels, all_preds)
    prec = precision_score(labels, all_preds, zero_division=0)
    rec = recall_score(labels, all_preds, zero_division=0)
    f1 = f1_score(labels, all_preds, zero_division=0)
    results = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
    print(f"  CodeBERT on {label}: Acc={acc:.3f} Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f}")
    return results

cb_ai = eval_codebert(ai_test)
# 人类结果复用实验三
cb_human = {"accuracy": 0.781, "precision": 0.794, "recall": 0.833, "f1": 0.813}

# ============================================================
# 4. Code2Vec
# ============================================================
print("\n" + "=" * 60)
print("步骤四：Code2Vec")
print("=" * 60)

def eval_code2vec(test_df):
    c2v_dir = os.path.join(script_dir, "exp3_output", "code2vec")
    model_path = os.path.join(c2v_dir, "best_model.pt")
    if not os.path.exists(model_path):
        print("  [SKIP] Code2Vec 模型文件不存在")
        return None

    sys.path.insert(0, script_dir)
    from experiment3_code2vec import (
        extract_code_from_diff, extract_ast_paths,
        encode_paths, Code2VecModel, DEVICE
    )

    # 用 AI 测试集的数据提取路径
    records = []
    for _, row in test_df.iterrows():
        diff = diff_map.get(row["pr_id"], "")
        code = extract_code_from_diff(diff)
        paths = extract_ast_paths(code)
        if len(paths) >= 5:
            records.append({"pr_id": row["pr_id"], "paths": paths, "label": row["merged"]})

    if len(records) < 10:
        print(f"  [SKIP] AST 路径提取成功仅 {len(records)} 条")
        return None

    # 从 checkpoint 读取原始词汇表大小
    ckpt = torch.load(model_path, map_location=DEVICE)
    token_vocab_size = ckpt["token_embedding.weight"].shape[0]
    path_vocab_size = ckpt["path_embedding.weight"].shape[0]

    model = Code2VecModel(token_vocab_size, path_vocab_size).to(DEVICE)
    model.load_state_dict(ckpt)
    model.eval()

    # 构建词汇表并编码（使用原始词汇表大小）
    token_vocab, path_vocab = {"<PAD>":0,"<UNK>":1}, {"<PAD>":0,"<UNK>":1}
    for r in records:
        for s, pt, e in r["paths"]:
            if s not in token_vocab: token_vocab[s] = len(token_vocab)
            if e not in token_vocab: token_vocab[e] = len(token_vocab)
            for p in pt:
                if p not in path_vocab: path_vocab[p] = len(path_vocab)
    # 确保 vocab size 与模型匹配（补齐 UNK）
    for i in range(len(token_vocab), token_vocab_size):
        token_vocab[f"<PLACEHOLDER_{i}>"] = i
    for i in range(len(path_vocab), path_vocab_size):
        path_vocab[f"<PLACEHOLDER_{i}>"] = i

    encoded = encode_paths(records, token_vocab, path_vocab)
    preds, labels = [], []
    from experiment3_code2vec import Code2VecDataset, collate_fn
    from torch.utils.data import DataLoader

    ds = Code2VecDataset(encoded)
    loader = DataLoader(ds, batch_size=16, collate_fn=collate_fn)

    with torch.no_grad():
        for batch in loader:
            start_ids = batch["start_ids"].to(DEVICE)
            path_seqs = batch["path_seqs"].to(DEVICE)
            end_ids = batch["end_ids"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            logits, _ = model(start_ids, path_seqs, end_ids, mask)
            preds.extend(logits.argmax(dim=-1).cpu().numpy())
            labels.extend(batch["label"].numpy())

    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    results = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
    print(f"  Code2Vec on AI: Acc={acc:.3f} Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f}")
    return results

c2v_ai = eval_code2vec(ai_test)
c2v_human = {"accuracy": 0.552, "precision": 0.610, "recall": 0.600, "f1": 0.605}

# ============================================================
# 5. 大语言模型
# ============================================================
print("\n" + "=" * 60)
print("步骤五：大语言模型 (qwen-turbo, Zero-shot + diff+pr)")
print("=" * 60)

def call_llm(messages, max_tok=200):
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model="qwen-turbo", messages=messages,
            temperature=0.1, max_tokens=max_tok, timeout=30)
        choices = getattr(resp, "choices", None)
        if choices and len(choices) > 0:
            content = getattr(choices[0].message, "content", None)
            if content: return content, time.time() - t0
        return getattr(resp, "text", "") or "(empty)", time.time() - t0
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

def call_llm_gen(messages, max_tok=150):
    try:
        resp = client.chat.completions.create(
            model="qwen-turbo", messages=messages,
            temperature=0.3, max_tokens=max_tok, timeout=30)
        choices = getattr(resp, "choices", None)
        if choices and len(choices) > 0:
            return getattr(choices[0].message, "content", "") or ""
        return ""
    except Exception as e:
        return f"[Error] {str(e)[:50]}"

def eval_llm_mp(test_df, sample_limit=60):
    results = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        if i >= sample_limit: break
        diff = diff_map.get(row["pr_id"], "")[:1500]
        ctx = (f"PR Title: {row['title']}\nDescription: {str(row.get('body',''))[:300]}\n"
               f"Files: {row['changed_file_count']}, +{row['additions']} -{row['deletions']}\nDiff:\n{diff}")
        prompt = ("You are a code reviewer. Predict if this PR will be MERGED.\n\n"
                  f"{ctx}\n\nOutput: <decision>MERGE</decision> or <decision>NOT_MERGE</decision>")
        resp, _ = call_llm([{"role":"system","content":"You are a code review assistant."},
                            {"role":"user","content":prompt}])
        pred = parse_decision(resp)
        results.append({"true": row["merged"], "pred": pred})
        if (i+1) % 20 == 0:
            a = sum(1 for r in results if r["true"]==r["pred"])/len(results)
            print(f"  [{i+1}/{sample_limit}] Acc={a:.3f}")
    yt = [r["true"] for r in results]
    yp = [r["pred"] for r in results]
    return {"accuracy":accuracy_score(yt,yp),"precision":precision_score(yt,yp,zero_division=0),
            "recall":recall_score(yt,yp,zero_division=0),"f1":f1_score(yt,yp,zero_division=0)}

llm_ai = eval_llm_mp(ai_test)
print(f"\n  qwen-turbo on AI: Acc={llm_ai['accuracy']:.3f} F1={llm_ai['f1']:.3f}")
llm_human = {"accuracy": 0.800, "precision": 0.750, "recall": 0.900, "f1": 0.818}

# 修改输出标签
llm_ai["model"] = "qwen-turbo"

# ============================================================
# 6. Review Comment Generation（AI 代码）
# ============================================================
print("\n" + "=" * 60)
print("步骤六：Review Comment Generation（AI 代码审查意见生成）")
print("=" * 60)

def compute_bleu(preds, refs):
    m, t = 0, 0
    for p, r in zip(preds, refs):
        pt, rt = p.split(), r.split()
        if not pt: continue
        m += sum(1 for w in pt if w in rt)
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

gen_prompt = "Review the following code changes and provide constructive feedback:\n\n{diff}\n\nReview:"
gen_texts, ref_texts = [], []

# 从 JSON 中找 AI 代码的 review comments
review_comment_map = {}
for r in raw:
    cmts = r.get("review_comments", [])
    if cmts and isinstance(cmts, list) and len(cmts) > 0:
        review_comment_map[r["pr_id"]] = cmts[0].get("body", "") if isinstance(cmts[0], dict) else cmts[0]

gen_count = 0
for _, row in ai_test.iterrows():
    if gen_count >= 10: break
    ref = review_comment_map.get(row["pr_id"], "")
    if not ref or len(ref) < 10: continue
    diff = diff_map.get(row["pr_id"], "")[:800]
    if not diff: continue
    ctx = (f"PR Title: {row['title']}\nDescription: {str(row.get('body',''))[:200]}\n"
           f"Files changed: {row['changed_file_count']}, +{row['additions']} -{row['deletions']}\n\nDiff:\n{diff}")
    resp = call_llm_gen([
        {"role": "system", "content": "You are a code reviewer. Provide concise feedback."},
        {"role": "user", "content": gen_prompt.format(diff=ctx)},
    ])
    gen_texts.append(resp[:200])
    ref_texts.append(ref[:200])
    gen_count += 1

bleu = compute_bleu(gen_texts, ref_texts)
rouge = compute_rouge_l(gen_texts, ref_texts)
print(f"  BLEU-1={bleu:.4f}  ROUGE-L={rouge:.4f}  (共{gen_count}条)")

# ============================================================
# 7. 汇总对比
# ============================================================
print("\n" + "=" * 60)
print("步骤七：多模型性能对比汇总")
print("=" * 60)

all_models = [
    ("SVM", ml_results["SVM"]["human_f1"], ml_results["SVM"]["ai_f1"]),
    ("Random Forest", ml_results["Random Forest"]["human_f1"], ml_results["Random Forest"]["ai_f1"]),
    ("Code2Vec", c2v_human["f1"], c2v_ai["f1"] if c2v_ai else 0),
    ("CodeBERT", cb_human["f1"], cb_ai["f1"] if cb_ai else 0),
    ("qwen-turbo (Zero-shot)", llm_human["f1"], llm_ai["f1"]),
]
print(f"\n  {'Model':25s} {'人类F1':>8s} {'AI F1':>8s} {'变化':>8s}")
print("  " + "-" * 50)
for name, hf, af in all_models:
    if af == 0 and name != "SVM":
        print(f"  {name:25s} {hf:8.3f} {'SKIP':>8s} {'--':>8s}")
    else:
        print(f"  {name:25s} {hf:8.3f} {af:8.3f} {af-hf:8.3f}")

# 可视化
fig, ax = plt.subplots(figsize=(12, 6))
valid = [(n, h, a) for n, h, a in all_models if a != 0]
names = [v[0] for v in valid]
human_f1s = [v[1] for v in valid]
ai_f1s = [v[2] for v in valid]

x = np.arange(len(names))
w = 0.35
ax.bar(x - w/2, human_f1s, w, label="人类代码", color="#339af0", alpha=0.8)
ax.bar(x + w/2, ai_f1s, w, label="AI生成代码", color="#f59f00", alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=9, rotation=15)
ax.set_ylabel("F1 Score")
ax.set_title("全模型对比：人类代码 vs AI生成代码")
ax.legend()
ax.set_ylim(0, 1)
for i, (n, h, a) in enumerate(zip(names, human_f1s, ai_f1s)):
    ax.annotate(f"{a-h:+.2f}", (i, max(h, a) + 0.03), ha="center", fontsize=8, color="red" if a<h else "green")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/all_models_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  [OK] all_models_comparison.png")

# 汇总输出
print("\n" + "=" * 60)
print("实验结果汇总")
print("=" * 60)
print(f"  AI 代码数据集: {len(ai_test)} 条 (Merge率 {ai_test['merged'].mean():.2%})")
print(f"  RCG: BLEU-1={bleu:.4f} ROUGE-L={rouge:.4f}")
print(f"\n✅ 实验五完成！输出: {OUTPUT_DIR}")
