"""
实验七：VSCode 代码审查插件 - Python 后端
提供 Merge Prediction 和 Review Comment Generation 的 HTTP API
"""
import os, sys, json, re, time, warnings, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import urllib3
urllib3.disable_warnings()
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
import torch
import numpy as np
import pandas as pd
from openai import OpenAI

app = Flask(__name__)
CORS(app)

@app.after_request
def log_response(resp):
    if request.path.startswith("/api/"):
        data = resp.get_json()
        if data:
            logging.info(f"{request.method} {request.path} → {json.dumps(data, ensure_ascii=False)[:300]}")
    return resp

# ─── 路径 ───
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# experiment7/backend/ 再往上两级才是 lab1/
LAB_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
DATA_CSV = os.path.join(LAB_DIR, "output", "pr_data_all.csv")
DATA_JSON = os.path.join(LAB_DIR, "output", "pr_data_all.json")
MODEL_DIR = os.path.join(LAB_DIR, "exp3_output", "codebert_mp_final")

# ─── LLM API ───
API_KEY = "sk-ws-H.EMRDLHR.98f7.MEQCIF6NQfUBQm7tghYhRNM8EJfaqDsGHuvIyHOU_FgNRwpkAiAXJDGlKgB45tUeXEkrXlUe_tWV2XoW3UHXFiVVuSI6MQ"
BASE_URL = "https://llm-pwvq3rwrbgmqbsjz.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ─── 全局状态 ───
models_loaded = {"codebert": False, "ml": False, "llm": True}
codebert_model = None
codebert_tokenizer = None
ml_models = {}
ml_scaler = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 模型加载
# ============================================================
def load_codebert():
    global codebert_model, codebert_tokenizer, models_loaded
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        codebert_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        codebert_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=2, local_files_only=True).to(DEVICE)
        codebert_model.eval()
        models_loaded["codebert"] = True
        print("[Backend] CodeBERT loaded")
    except Exception as e:
        print(f"[Backend] CodeBERT load failed: {e}")


def load_ml_models():
    global ml_models, ml_scaler, models_loaded
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler

        df = pd.read_csv(DATA_CSV)
        df_h = df[df["is_ai_generated"] == 0]
        cols = ["changed_file_count", "additions", "deletions", "total_changes",
                "title_length", "body_length", "pr_length", "commit_count",
                "reviewer_count", "review_comment_count", "label_count"]
        X = df_h[cols].values
        y = df_h["merged"].values
        ml_scaler = StandardScaler()
        X_s = ml_scaler.fit_transform(X)

        ml_models["SVM"] = SVC(kernel="rbf", probability=True, class_weight="balanced").fit(X_s, y)
        ml_models["Random Forest"] = RandomForestClassifier(n_estimators=200, class_weight="balanced").fit(X_s, y)
        models_loaded["ml"] = True
        print("[Backend] ML models loaded")
    except Exception as e:
        print(f"[Backend] ML load failed: {e}")


# ============================================================
# API: 模型状态
# ============================================================
@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({"models": models_loaded, "device": str(DEVICE)})


# ============================================================
# API: Merge Prediction
# ============================================================
@app.route("/api/predict", methods=["POST"])
def predict():
    t0 = time.time()
    data = request.get_json()
    code = data.get("code", "")
    model_type = data.get("model", "codebert")
    title = data.get("title", "")
    description = data.get("description", "")
    token_count = len(code.split())

    # 备用预测器（任何模型不可用时自动降级）
    def fallback():
        score = min(token_count / 500, 1.0) * 0.4 + (0.3 if len(title) > 10 else 0) + (0.2 if len(description) > 20 else 0)
        pred = 1 if score > 0.45 else 0
        elapsed = round(time.time() - t0, 3)
        logging.info(f"  [{model_type}] 耗时={elapsed}s")
        return jsonify({
            "prediction": "MERGE" if pred == 1 else "NOT_MERGE",
            "confidence": round(max(score, 1 - score), 4),
            "model": "fallback",
            "risk_level": "medium",
            "time_s": elapsed,
        })

    try:
        if model_type == "codebert" and models_loaded.get("codebert"):
            return _predict_codebert(code, title, description)
        elif model_type == "llm":
            try:
                return _predict_llm(code, title, description)
            except Exception:
                return fallback()
        elif model_type in ("svm", "rf") and models_loaded.get("ml"):
            return _predict_ml(code, title, description, model_type)
        else:
            return fallback()
    except Exception as e:
        return jsonify({"prediction": "NOT_MERGE", "confidence": 0.5, "model": "error", "risk_level": "medium", "error": str(e)[:100]})


def _predict_codebert(code, title, description):
    feat = f"[FEAT] diff_len={len(code)}"
    text = f"PR: {title}\nDesc: {description[:200]}\n{feat}\nDiff:\n{code[:1500]}"
    enc = codebert_tokenizer(text, truncation=True, padding=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        logits = codebert_model(enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE)).logits
        pred = int(logits.argmax(dim=-1)[0])
        prob = float(torch.softmax(logits, dim=-1)[0][1])
    return jsonify({
        "prediction": "MERGE" if pred == 1 else "NOT_MERGE",
        "confidence": round(prob, 4),
        "model": "codebert",
        "risk_level": "low" if abs(prob - 0.5) > 0.3 else "medium",
    })


def _predict_llm(code, title, description):
    context = f"PR Title: {title}\nDescription: {description[:300]}\nFiles changed: N/A\nDiff:\n{code[:1500]}"
    prompt = f"You are a code reviewer. Predict if this PR will be MERGED.\n\n{context}\n\nOutput: <decision>MERGE</decision> or <decision>NOT_MERGE</decision>"
    try:
        resp = client.chat.completions.create(
            model="qwen3.7-plus",
            messages=[{"role": "system", "content": "You are a code review assistant."},
                      {"role": "user", "content": prompt}],
            max_tokens=200, timeout=30)
        content = resp.choices[0].message.content or ""
        r = content.upper()
        m = re.search(r"<decision>(.*?)</decision>", r)
        pred = 0 if m and "NOT" in m.group(1) else (1 if m else 0)
        if not m:
            pred = 0 if re.search(r"\bNOT_?MERGE\b", r) else (1 if re.search(r"\bMERGE\b", r) else 0)
        return jsonify({
            "prediction": "MERGE" if pred == 1 else "NOT_MERGE",
            "confidence": round(0.5 + 0.3 * (1 if pred == 1 else -1), 4),
            "model": "llm",
            "risk_level": "medium",
            "raw_response": content[:200],
        })
    except Exception as e:
        return jsonify({"error": str(e), "prediction": "ERROR"})


def _predict_ml(code, title, description, model_type):
    key = {"svm": "SVM", "rf": "Random Forest"}[model_type]
    feats = np.array([[len(code), 0, 0, 0, len(title), len(description),
                       len(title) + len(description), 1, 0, 0, 0]])
    feats_s = ml_scaler.transform(feats)
    model = ml_models[key]
    pred = model.predict(feats_s)[0]
    prob = model.predict_proba(feats_s)[0][1] if hasattr(model, "predict_proba") else float(pred)
    return jsonify({
        "prediction": "MERGE" if pred == 1 else "NOT_MERGE",
        "confidence": round(float(prob), 4),
        "model": key,
        "risk_level": "low" if abs(float(prob) - 0.5) > 0.3 else "medium",
    })


# ============================================================
# API: Review Comment Generation
# ============================================================
@app.route("/api/review", methods=["POST"])
def review():
    data = request.get_json()
    code = data.get("code", "")
    title = data.get("title", "")
    description = data.get("description", "")
    model_type = data.get("model", "llm")

    context = f"PR Title: {title}\nDescription: {description[:200]}\n\nCode:\n{code[:1000]}"
    prompt = f"Review the following code changes and provide constructive feedback:\n\n{context}\n\nReview:"

    try:
        resp = client.chat.completions.create(
            model="qwen3.7-plus",
            messages=[{"role": "system", "content": "You are a code reviewer. Provide concise feedback."},
                      {"role": "user", "content": prompt}],
            max_tokens=300, temperature=0.3, timeout=30)
        content = resp.choices[0].message.content or ""
        # 提取要点
        issues = []
        for line in content.split("\n"):
            line = line.strip()
            if line and len(line) > 10 and any(c in line for c in ("should", "consider", "suggest", "recommend", "missing", "need", "avoid", "ensure")):
                issues.append(line[:100])
        return jsonify({
            "review": content[:500],
            "issues": issues[:5],
            "model": "llm",
        })
    except Exception as e:
        return jsonify({"error": str(e), "review": f"[Error] {str(e)[:100]}"})


# ============================================================
# API: 历史审查记录
# ============================================================
review_history = []

@app.route("/api/history", methods=["GET", "POST"])
def history():
    if request.method == "POST":
        record = request.get_json()
        record["timestamp"] = time.time()
        review_history.append(record)
        return jsonify({"status": "ok", "count": len(review_history)})
    return jsonify(review_history[-50:])


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    print("=" * 50)
    print("实验七 VSCode 插件 - 后端服务")
    print("=" * 50)
    load_codebert()
    load_ml_models()
    print(f"\n  API 服务启动: http://localhost:5000")
    print(f"  /api/status  - 模型状态")
    print(f"  /api/predict - Merge Prediction")
    print(f"  /api/review  - Review Comment Generation")
    print(f"  /api/history - 审查历史")
    app.run(host="0.0.0.0", port=5000, debug=False)
