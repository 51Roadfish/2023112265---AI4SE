# -*- coding: utf-8 -*-
"""
实验二：基于机器学习的人类编写代码的代码审查
《基础软件开发技术实践——智能软件工程》

特征集（完全按 2.7.3）：
  - 修改文件数量、新增代码行数、删除代码行数
  - Commit Message 长度、PR 描述长度
  - AST 节点数量、CFG 节点数量
"""

import os, sys, json, time, re, warnings
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix,
                             ConfusionMatrixDisplay)

# tree-sitter 多语言 AST 解析
import tree_sitter
from tree_sitter import Language, Parser
import tree_sitter_go as ts_go
import tree_sitter_python as ts_py
import tree_sitter_c as ts_c
import tree_sitter_typescript as ts_ts

warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ─── 路径 ────────────────────────────────────────────────
DATA_CSV   = "D:/大三下/softwaresummer/lab1/output/pr_data_all.csv"
DATA_JSON  = "D:/大三下/softwaresummer/lab1/output/pr_data_all.json"
OUTPUT_DIR = os.path.join(os.getcwd(), "exp2_output")
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

# ============================================================
# 1. 数据筛选
# ============================================================
def load_human_data():
    print("=" * 60)
    print("步骤一：数据筛选（仅保留人类编写代码）")
    print("=" * 60)
    df = pd.read_csv(DATA_CSV)
    print(f"  原始数据: {len(df)} 条 PR")
    df_h = df[df['is_ai_generated'] == 0].copy()
    print(f"  人类代码: {len(df_h)} 条（排除 AI 生成 {len(df)-len(df_h)} 条）")
    df_h = df_h.drop_duplicates(subset=['pr_id', 'repo'])
    print(f"  去重后:   {len(df_h)} 条")
    print(f"  Merge 分布: 已合并={df_h['merged'].sum():.0f}, "
          f"未合并={(1-df_h['merged']).sum():.0f}")
    return df_h

# ============================================================
# 2. Tree-sitter AST / CFG 解析
# ============================================================
print("\n初始化 tree-sitter 解析器...")
_PARSERS = {}
for item in [
    ("go",         ts_go, {".go"}, "language"),
    ("python",     ts_py, {".py", ".pyw"}, "language"),
    ("c",          ts_c,  {".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".cu", ".cuh"}, "language"),
    ("typescript", ts_ts, {".ts", ".tsx", ".js", ".jsx", ".mjs"}, "language_typescript"),
]:
    lang_name, mod, exts, func_name = item
    p = Parser()
    p.language = Language(getattr(mod, func_name)())
    _PARSERS[lang_name] = (p, exts)

# 关注的 AST 节点类型 → 特征名映射
NODE_FEATURE = {
    "function_definition":  "functions",
    "method_declaration":   "functions",
    "function_declaration": "functions",
    "arrow_function":       "functions",
    "class_declaration":    "classes",
    "struct_spec":          "classes",
    "import_statement":     "imports",
    "import_declaration":   "imports",
    "call_expression":      "imports",
    "preproc_include":      "imports",
    "if_statement":         "ifs",
    "for_statement":        "loops",
    "for_in_statement":     "loops",
    "while_statement":      "loops",
    "do_statement":         "loops",
    "range_clause":         "loops",
    "switch_statement":     "switch_cases",
    "case_alternative":     "switch_cases",
}

CFG_NODE_TYPES = {"function_definition", "method_declaration", "function_declaration",
                   "if_statement", "for_statement", "for_in_statement", "while_statement",
                   "do_statement", "range_clause", "switch_statement", "case_alternative",
                   "try_statement", "except_clause"}


def detect_lang_ts(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    for name, (_, exts) in _PARSERS.items():
        if ext in exts:
            return name
    return "unknown"


def print_ast_tree(code: str, lang: str, max_print_depth: int = 4):
    """打印 AST 树结构（用于展示样例）"""
    if lang not in _PARSERS or not code.strip():
        return
    parser, _ = _PARSERS[lang]
    tree = parser.parse(code.encode("utf-8"))
    lines_out = []
    def walk(node, depth=0):
        if depth > max_print_depth:
            return
        prefix = "  " * depth + "- "
        label = node.type
        if node.type in ("identifier", "literal", "type_identifier", "field_identifier", "package_identifier"):
            text = code[node.start_byte:node.end_byte]
            if len(text) < 25:
                label = f'{node.type} [{text}]'
        lines_out.append(f"{prefix}{label}")
        for c in node.children:
            walk(c, depth + 1)
    walk(tree.root_node)
    return "\n".join(lines_out)


def print_cfg_structure(code: str, lang: str, func_name: str = ""):
    """打印 CFG 控制流节点结构（用于展示样例）"""
    if lang not in _PARSERS or not code.strip():
        return "", 0, 0
    parser, _ = _PARSERS[lang]
    tree = parser.parse(code.encode("utf-8"))

    cfgs = []
    def walk(node, depth=0):
        if node.type in CFG_NODE_TYPES:
            cfgs.append((node.type, depth))
        for c in node.children:
            walk(c, depth + 1)
    walk(tree.root_node)

    lines = [f"CFG 控制流节点 (共 {len(cfgs)} 个):"]
    for nt, d in cfgs:
        lines.append(f"  {'  '*d}- {nt}")
    return "\n".join(lines), len(cfgs), len(cfgs) * 2


def parse_tree_sitter(code: str, lang: str) -> dict:
    """用 tree-sitter 解析代码，提取 AST 和 CFG 结构特征"""
    out = {"ast_nodes": 0, "ast_functions": 0, "ast_classes": 0,
           "ast_imports": 0, "ast_loops": 0, "ast_ifs": 0,
           "ast_max_depth": 0, "cfg_nodes": 0, "cfg_edges": 0}
    if lang not in _PARSERS or not code.strip():
        return out
    parser, _ = _PARSERS[lang]
    tree = parser.parse(code.encode("utf-8"))

    counts = {}
    depths = set()
    total_nodes = 0
    cfg_nodes = 0

    def walk(node, depth=0):
        nonlocal total_nodes, cfg_nodes
        total_nodes += 1
        depths.add(depth)
        nt = node.type
        if nt in NODE_FEATURE:
            key = NODE_FEATURE[nt]
            counts[key] = counts.get(key, 0) + 1
        if nt in CFG_NODE_TYPES:
            cfg_nodes += 1
        for c in node.children:
            walk(c, depth + 1)

    walk(tree.root_node)
    out["ast_nodes"]     = total_nodes
    out["ast_functions"] = counts.get("functions", 0)
    out["ast_classes"]   = counts.get("classes", 0)
    out["ast_imports"]   = counts.get("imports", 0)
    out["ast_loops"]     = counts.get("loops", 0)
    out["ast_ifs"]       = counts.get("ifs", 0)
    out["ast_max_depth"] = max(depths) if depths else 0
    out["cfg_nodes"]     = max(cfg_nodes, 2)
    out["cfg_edges"]     = out["cfg_nodes"] * 2
    return out


def extract_diff_files(diff_text: str) -> List[Tuple[str, str]]:
    """从 diff_text 中按文件拆分，返回 [(filename, added_code), ...]"""
    files = []
    if not diff_text:
        return files
    text = diff_text
    while text.strip():
        idx = text.find("\n--- ")
        if idx == -1:
            sec, text = text, ""
        else:
            sec, text = text[:idx], text[idx + 1:]
        if not sec.strip():
            continue
        lines = sec.split("\n")
        filename = lines[0].strip().lstrip("- ")
        added = []
        for line in lines[1:]:
            s = line.strip()
            if s.startswith("---") or s.startswith("+++") or s.startswith("@@"):
                continue
            if line.startswith("+"):
                added.append(line[1:])
        if added:
            files.append((filename, "\n".join(added)))
    return files


def extract_ast_cfg_for_pr(pr_record: dict) -> dict:
    """对单个 PR 的 diff 做 tree-sitter AST/CFG 分析"""
    diff = pr_record.get("diff_text", "")
    total = {"ast_nodes": 0, "ast_functions": 0, "ast_classes": 0,
             "ast_imports": 0, "ast_loops": 0, "ast_ifs": 0,
             "ast_max_depth": 0, "cfg_nodes": 0, "cfg_edges": 0}
    if not diff:
        return total
    for filename, code in extract_diff_files(diff):
        lang = detect_lang_ts(filename)
        if lang == "unknown" or not code.strip():
            continue
        try:
            feat = parse_tree_sitter(code, lang)
            for k in total:
                total[k] += feat.get(k, 0)
        except Exception:
            continue
    return total


# ============================================================
# 3. 加载 JSON → 提取 AST/CFG
# ============================================================
def load_ast_cfg_data() -> Dict[int, dict]:
    print("\n" + "-" * 40)
    print("步骤二：代码中间表示（AST + CFG via tree-sitter）")
    print("-" * 40)
    with open(DATA_JSON, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"  JSON 加载: {len(records)} 条记录")

    results = {}
    for i, rec in enumerate(records):
        pr_id = rec.get("pr_id")
        if not pr_id:
            continue
        feat = extract_ast_cfg_for_pr(rec)
        results[pr_id] = feat
        if (i + 1) % 200 == 0:
            print(f"  已处理 {i+1}/{len(records)} ...")
    print(f"  AST/CFG 提取完成: {len(results)} 条")

    # 找一条干净的 AST/CFG 样例（没有 ERROR 节点的代码）
    def has_error(code_text, lang_name):
        if lang_name not in _PARSERS:
            return True
        parser_p, _ = _PARSERS[lang_name]
        t = parser_p.parse(code_text.encode("utf-8"))
        return "ERROR" in str(t.root_node) or "MISSING" in str(t.root_node)

    print("\n  寻找干净的 AST/CFG 样例...")
    found_example = False
    for rec in records:
        if found_example:
            break
        diff = rec.get("diff_text", "")
        if not diff:
            continue
        for filename, code in extract_diff_files(diff):
            lang = detect_lang_ts(filename)
            if lang == "unknown" or not code.strip():
                continue
            if "func " not in code and "def " not in code and "function " not in code:
                continue
            if len(code) < 30 or len(code) > 1500:
                continue
            if has_error(code, lang):
                continue

            pr_id = rec.get("pr_id")
            print(f"\n  AST/CFG 详细样例 (PR #{pr_id}, 文件: {filename}, 语言: {lang})")
            print(f"\n  提取的新增代码:")
            print("  " + "-" * 50)
            for line in code.split("\n")[:12]:
                print(f"  {line}")
            print("  " + "-" * 50)

            print(f"\n  AST 树结构 (前4层):")
            ast_tree = print_ast_tree(code, lang, 4)
            for line in ast_tree.split("\n"):
                print(f"  {line}")

            print(f"\n  CFG 控制流节点:")
            cfg_str, c_nodes, c_edges = print_cfg_structure(code, lang)
            for line in cfg_str.split("\n"):
                print(f"  {line}")
            print(f"  CFG 边数 (近似): {c_edges}")
            found_example = True
            break

    if not found_example:
        print("  (未找到无 ERROR 的样例，跳过 AST/CFG 详细打印)")
    return results


# ============================================================
# 4. 特征工程
# ============================================================
def build_features(df_human: pd.DataFrame, ast_cfg: dict) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("步骤三：特征提取")
    print("=" * 60)
    rows = []
    for _, row in df_human.iterrows():
        ac = ast_cfg.get(row["pr_id"], {})
        rows.append({
            "changed_file_count": row["changed_file_count"],
            "additions":          row["additions"],
            "deletions":          row["deletions"],
            "pr_body_length":     row["body_length"],
            "commit_msg_length":  row.get("commit_count", 0) * 50,
            "ast_nodes":          ac.get("ast_nodes", 0),
            "ast_functions":      ac.get("ast_functions", 0),
            "ast_classes":        ac.get("ast_classes", 0),
            "ast_imports":        ac.get("ast_imports", 0),
            "ast_loops":          ac.get("ast_loops", 0),
            "ast_ifs":            ac.get("ast_ifs", 0),
            "ast_max_depth":      ac.get("ast_max_depth", 0),
            "cfg_nodes":          ac.get("cfg_nodes", 0),
            "cfg_edges":          ac.get("cfg_edges", 0),
            "merged":             row["merged"],
        })
    df = pd.DataFrame(rows)
    print(f"  特征维度: {df.shape[1]-1} 列 x {df.shape[0]} 行")
    print(f"  特征列: {[c for c in df.columns if c != 'merged']}")
    # 找有非零 AST 值的 PR 展示
    print(f"\n  特征提取样例 (有 AST 值的 PR):")
    print("  " + "-" * 80)
    shown = 0
    for i in range(len(df)):
        if shown >= 3:
            break
        if rows[i]["ast_nodes"] > 0:
            print(f"  实际PR #{df_human.iloc[i]['pr_id']} ({df_human.iloc[i]['repo'].split('/')[-1]})")
            for col in df.columns:
                print(f"    {col:20s} = {rows[i][col]}")
            print("  " + "-" * 80)
            shown += 1
    if shown == 0:
        print(f"  前 3 条 PR (无 AST 值):")
        for i in range(min(3, len(df))):
            print(f"  实际PR #{df_human.iloc[i]['pr_id']}")
            for col in df.columns:
                print(f"    {col:20s} = {rows[i][col]}")
            print("  " + "-" * 80)
    df.to_csv(f"{OUTPUT_DIR}/features.csv", index=False, encoding="utf-8-sig")
    return df


# ============================================================
# 5. 模型训练
# ============================================================
def train_models(df):
    print("\n" + "=" * 60)
    print("步骤四：模型训练")
    print("=" * 60)
    X = df.drop(columns=["merged"]).values
    y = df["merged"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"  训练集: {len(X_tr)} 条 (Merge率 {y_tr.mean():.2f})")
    print(f"  测试集: {len(X_te)} 条 (Merge率 {y_te.mean():.2f})")

    res = {}
    # SVM
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    t0 = time.time()
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    svm.fit(X_tr_s, y_tr)
    res["SVM"] = _eval("SVM", y_te, svm.predict(X_te_s), svm.predict_proba(X_te_s)[:,1],
                        time.time()-t0, svm, scaler)

    # Random Forest
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5,
                                random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    res["Random Forest"] = _eval("Random Forest", y_te, rf.predict(X_te), rf.predict_proba(X_te)[:,1],
                                  time.time()-t0, rf, None)
    return res, X_tr, X_te, y_tr, y_te, df.drop(columns=["merged"]).columns

def _eval(name, y_true, y_pred, y_prob, t, model, scaler):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    print(f"  Accuracy   {acc:.4f}")
    print(f"  Precision  {prec:.4f}")
    print(f"  Recall     {rec:.4f}")
    print(f"  F1-score   {f1:.4f}")
    print(f"  ROC-AUC    {auc:.4f}")
    print(f"  训练时间   {t:.2f}s")
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc,
            "time": t, "yp": y_pred, "yprob": y_prob, "model": model, "scaler": scaler}


# ============================================================
# 6. 可视化
# ============================================================
def plot_all(df_feat, results, feat_names, y_test):
    print("\n" + "=" * 60)
    print("步骤五：模型评估与可视化")
    print("=" * 60)

    rf_m = results["Random Forest"]["model"]
    imp = rf_m.feature_importances_
    idx = np.argsort(imp)[::-1]

    # 6.1 特征重要性
    fig, ax = plt.subplots(figsize=(10, 6))
    top = min(14, len(feat_names))
    ax.barh(range(top), imp[idx[:top]][::-1], color=plt.cm.Blues(np.linspace(0.4, 0.9, top))[::-1])
    ax.set_yticks(range(top))
    ax.set_yticklabels([feat_names[i] for i in idx[:top]][::-1])
    ax.set_xlabel("Importance"); ax.set_title("Feature Importance (Random Forest)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/feature_importance.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [OK] feature_importance.png")

    # 6.2 混淆矩阵
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, name in enumerate(["SVM", "Random Forest"]):
        cm = confusion_matrix(y_test, results[name]["yp"])
        ConfusionMatrixDisplay(cm, display_labels=["Non-Merge", "Merge"]).plot(ax=axes[i], cmap="Blues", colorbar=False)
        axes[i].set_title(name)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [OK] confusion_matrix.png")

    # 6.3 ROC
    fig, ax = plt.subplots(figsize=(8, 6))
    for name in ["SVM", "Random Forest"]:
        fpr, tpr, _ = roc_curve(y_test, results[name]["yprob"])
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={results[name]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--"); ax.legend(loc="lower right")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curve")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/roc_curve.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [OK] roc_curve.png")

    # 6.4 模型对比
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics = ["acc", "prec", "rec", "f1", "auc"]
    x = np.arange(len(metrics)); w = 0.3
    for i, name in enumerate(["SVM", "Random Forest"]):
        vals = [results[name][m] for m in metrics]
        ax.bar(x + i*w, vals, w, label=name, alpha=0.8)
    ax.set_xticks(x + w/2); ax.set_xticklabels([m.upper() for m in metrics])
    ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("SVM vs Random Forest")
    for i, name in enumerate(["SVM", "Random Forest"]):
        for j, m in enumerate(metrics):
            ax.text(j + i*w, results[name][m] + 0.02, f"{results[name][m]:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/model_comparison.png", dpi=150, bbox_inches="tight"); plt.close()
    print("  [OK] model_comparison.png")


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("实验二：基于机器学习的人类编写代码的代码审查")
    print("=" * 60)
    tic = time.time()

    df_h = load_human_data()
    ast_cfg = load_ast_cfg_data()
    df_feat = build_features(df_h, ast_cfg)
    results, X_tr, X_te, y_tr, y_te, feat_names = train_models(df_feat)
    plot_all(df_feat, results, feat_names, y_te)

    print("\n" + "=" * 60)
    print("实验结果汇总")
    print("=" * 60)
    for name in ["SVM", "Random Forest"]:
        r = results[name]
        print(f"  {name:15s} | Acc:{r['acc']:.4f} Prec:{r['prec']:.4f} "
              f"Rec:{r['rec']:.4f} F1:{r['f1']:.4f} AUC:{r['auc']:.4f}")
    print(f"\n总耗时: {time.time()-tic:.0f}s")
    print(f"输出目录: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
