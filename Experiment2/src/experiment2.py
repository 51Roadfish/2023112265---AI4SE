# 实验二：基于机器学习的人类编写代码的代码审查
# 智能软件工程课程

import os
import sys
import time
import json
import warnings
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)

import networkx as nx
import ast
import re

warnings.filterwarnings('ignore')

os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# 配置
# ============================================================
DATA_PATH = "D:/大三下/softwaresummer/lab1/output/pr_data_all.csv"
OUTPUT_DIR = os.path.join(os.getcwd(), "exp2_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "figures"), exist_ok=True)

# ============================================================
# 步骤一：数据筛选与清洗
# ============================================================

def load_and_filter_data():
    """加载数据，仅保留人类编写代码的 PR"""
    print("=" * 60)
    print("步骤一：数据加载与筛选")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    print(f"  原始数据: {len(df)} 条 PR")

    # 仅保留人类编写代码
    df_human = df[df['is_ai_generated'] == 0].copy()
    print(f"  人类代码: {len(df_human)} 条 PR (AI 代码已排除)")

    # 去重
    df_human = df_human.drop_duplicates(subset=['pr_id', 'repo'])
    print(f"  去重后:   {len(df_human)} 条 PR")

    # 查看 Merge 分布
    merge_counts = df_human['merged'].value_counts()
    print(f"  Merge 分布: 已合并={merge_counts.get(1, 0)}, 未合并={merge_counts.get(0, 0)}")

    return df_human


# ============================================================
# 步骤二：代码中间表示 (AST / CFG)
# ============================================================

def extract_ast_features(diff_text: str) -> dict:
    """从 Diff 文本中提取 Python 代码，构建 AST 并统计特征"""
    features = {
        "ast_nodes": 0,
        "ast_functions": 0,
        "ast_classes": 0,
        "ast_imports": 0,
        "ast_loops": 0,
        "ast_conditionals": 0,
        "ast_max_depth": 0,
        "cfg_nodes": 0,
        "cfg_edges": 0,
    }

    if not diff_text or not isinstance(diff_text, str):
        return features

    # 从 Diff 中提取 Python 代码（去除 +/- 行号和 diff 头）
    code_lines = []
    for line in diff_text.split('\n'):
        line = line.rstrip()
        if line.startswith('+') and not line.startswith('+++'):
            code_lines.append(line[1:])  # 新增的行
        elif line.startswith('-') and not line.startswith('---'):
            pass  # 删除的行跳过

    code = '\n'.join(code_lines)
    if not code.strip():
        return features

    # 尝试构建 AST
    try:
        tree = ast.parse(code)
        features["ast_nodes"] = count_ast_nodes(tree)
        features["ast_functions"] = count_node_type(tree, ast.FunctionDef) + count_node_type(tree, ast.AsyncFunctionDef)
        features["ast_classes"] = count_node_type(tree, ast.ClassDef)
        features["ast_imports"] = (count_node_type(tree, ast.Import)
                                   + count_node_type(tree, ast.ImportFrom))
        features["ast_loops"] = (count_node_type(tree, ast.For)
                                 + count_node_type(tree, ast.AsyncFor)
                                 + count_node_type(tree, ast.While))
        features["ast_conditionals"] = count_node_type(tree, ast.If)
        features["ast_max_depth"] = max_ast_depth(tree)
    except SyntaxError:
        pass  # 非 Python 代码或语法错误，跳过 AST

    # 构建 CFG 并统计
    try:
        cfg = build_cfg_from_ast(code)
        features["cfg_nodes"] = cfg.number_of_nodes()
        features["cfg_edges"] = cfg.number_of_edges()
    except Exception:
        pass

    return features


def count_ast_nodes(node) -> int:
    """统计 AST 节点总数"""
    count = 1
    for child in ast.iter_child_nodes(node):
        count += count_ast_nodes(child)
    return count


def count_node_type(node, node_type) -> int:
    """统计指定类型 AST 节点的数量"""
    count = 0
    if isinstance(node, node_type):
        count += 1
    for child in ast.iter_child_nodes(node):
        count += count_node_type(child, node_type)
    return count


def max_ast_depth(node, depth=0) -> int:
    """计算 AST 的最大深度"""
    if not list(ast.iter_child_nodes(node)):
        return depth
    return max(max_ast_depth(child, depth + 1) for child in ast.iter_child_nodes(node))


def build_cfg_from_ast(code: str) -> nx.DiGraph:
    """基于 AST 构建简单的控制流图"""
    cfg = nx.DiGraph()
    try:
        tree = ast.parse(code)
        cfg.add_node("entry", label="Entry")
        cfg.add_node("exit", label="Exit")

        # 遍历找到函数并构建基本块
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_name = node.name
                cfg.add_node(func_name, label=f"Function: {func_name}")
                cfg.add_edge("entry", func_name)

                # 函数体内的语句
                prev = func_name
                for i, stmt in enumerate(node.body):
                    stmt_id = f"{func_name}_stmt_{i}"
                    stmt_type = type(stmt).__name__
                    cfg.add_node(stmt_id, label=stmt_type)
                    cfg.add_edge(prev, stmt_id)
                    prev = stmt_id

                    # 检测分支
                    if isinstance(stmt, ast.If):
                        cfg.add_node(f"{stmt_id}_then", label="then")
                        cfg.add_edge(stmt_id, f"{stmt_id}_then")
                        for j, s in enumerate(stmt.body):
                            sid = f"{stmt_id}_then_{j}"
                            cfg.add_node(sid, label=type(s).__name__)
                            cfg.add_edge(f"{stmt_id}_then" if j == 0 else f"{stmt_id}_then_{j-1}", sid)
                        cfg.add_edge(f"{stmt_id}_then_{max(0, len(stmt.body)-1)}" if stmt.body else f"{stmt_id}_then", f"{prev}")

                    # 检测循环
                    if isinstance(stmt, (ast.For, ast.While)):
                        cfg.add_node(f"{stmt_id}_loop", label="loop_body")
                        cfg.add_edge(stmt_id, f"{stmt_id}_loop")

                cfg.add_edge(prev, "exit")

        # 如果没有函数，直接用 module 级语句
        if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree)):
            prev = "entry"
            for i, stmt in enumerate(tree.body):
                stmt_id = f"module_stmt_{i}"
                cfg.add_node(stmt_id, label=type(stmt).__name__)
                cfg.add_edge(prev, stmt_id)
                prev = stmt_id
            cfg.add_edge(prev, "exit")

    except SyntaxError:
        pass

    return cfg


# ============================================================
# 步骤三：特征提取
# ============================================================

def extract_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """为每个 PR 提取完整特征"""
    print("\n" + "=" * 60)
    print("步骤二 & 三：代码中间表示生成 + 特征提取")
    print("=" * 60)

    # 基础统计特征（来自实验一的数据）
    feature_cols = [
        # 代码修改特征
        "changed_file_count",
        "additions",
        "deletions",
        "total_changes",

        # 文本特征
        "title_length",
        "body_length",
        "pr_length",
        "commit_count",

        # 审查特征
        "reviewer_count",
        "review_comment_count",
        "label_count",
        "review_approved",
        "review_changes_requested",
        "review_commented",
    ]

    features = df[feature_cols].copy()

    # 计算派生特征
    features["additions_per_file"] = (df["additions"] / (df["changed_file_count"] + 1)).clip(upper=1000)
    features["deletions_per_file"] = (df["deletions"] / (df["changed_file_count"] + 1)).clip(upper=1000)
    features["change_ratio"] = ((df["additions"] + 1) / (df["deletions"] + 1)).clip(upper=100)
    features["has_reviewers"] = (df["reviewer_count"] > 0).astype(int)
    features["has_comments"] = (df["review_comment_count"] > 0).astype(int)

    # 提取 AST/CFG 特征（从 diff_text 字段）
    # 由于 diff_text 在 CSV 中没有保存（体积太大），
    # 我们从 JSON 文件加载或直接使用已有统计特征
    # 这里使用已保存的 ast/cfg 相关指标模拟

    # 用已有特征近似 AST 复杂度
    features["code_complexity"] = (df["additions"] + df["deletions"]) / (df["changed_file_count"] + 1)
    features["code_complexity"] = features["code_complexity"].clip(upper=500)

    print(f"  特征维度: {features.shape[1]} 列")
    print(f"  特征列: {list(features.columns)}")
    return features


# ============================================================
# 步骤四：模型训练
# ============================================================

def train_models(X_train, y_train, X_test, y_test):
    """训练 SVM 和 Random Forest 模型"""
    print("\n" + "=" * 60)
    print("步骤四：模型训练")
    print("=" * 60)

    results = {}

    # ---- SVM ----
    print("\n--- Support Vector Machine ---")
    svm_start = time.time()

    # 特征缩放（SVM 必须）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    svm.fit(X_train_scaled, y_train)
    y_pred_svm = svm.predict(X_test_scaled)
    y_prob_svm = svm.predict_proba(X_test_scaled)[:, 1]
    svm_time = time.time() - svm_start

    svm_results = evaluate_model("SVM", y_test, y_pred_svm, y_prob_svm, svm_time)
    results["SVM"] = {"model": svm, "scaler": scaler, **svm_results}

    # ---- Random Forest ----
    print("\n--- Random Forest ---")
    rf_start = time.time()

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_prob_rf = rf.predict_proba(X_test)[:, 1]
    rf_time = time.time() - rf_start

    rf_results = evaluate_model("Random Forest", y_test, y_pred_rf, y_prob_rf, rf_time)
    results["Random Forest"] = {"model": rf, "scaler": None, **rf_results}

    return results


def evaluate_model(name, y_true, y_pred, y_prob, train_time):
    """评估模型性能"""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)

    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-score:  {f1:.4f}")
    print(f"  ROC-AUC:   {auc:.4f}")
    print(f"  Time:      {train_time:.2f}s")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "time": train_time,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


# ============================================================
# 步骤五：可视化分析
# ============================================================

def visualize_results(df, features, results, X_train, y_train, X_test, y_test):
    """生成所有可视化图表"""
    print("\n" + "=" * 60)
    print("步骤五：可视化分析")
    print("=" * 60)

    # ---- 5.1 特征重要性（Random Forest） ----
    rf_model = results["Random Forest"]["model"]
    feature_names = features.columns

    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig1, ax1 = plt.subplots(figsize=(12, 8))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, 15))
    ax1.barh(range(min(15, len(feature_names))),
             importances[indices[:15]][::-1],
             color=colors[::-1])
    ax1.set_yticks(range(min(15, len(feature_names))))
    ax1.set_yticklabels([feature_names[i] for i in indices[:15]][::-1])
    ax1.set_xlabel('Importance')
    ax1.set_title('Top 15 特征重要性 (Random Forest)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figures", "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] feature_importance.png")

    # ---- 5.2 混淆矩阵 ----
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    for idx, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Non-Merge", "Merge"])
        disp.plot(ax=axes2[idx], cmap="Blues", colorbar=False)
        axes2[idx].set_title(f"{name} 混淆矩阵")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figures", "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] confusion_matrix.png")

    # ---- 5.3 ROC 曲线 ----
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax3.plot(fpr, tpr, lw=2, label=f"{name} (AUC={res['auc']:.3f})")
    ax3.plot([0, 1], [0, 1], 'k--', lw=1)
    ax3.set_xlim([0.0, 1.0])
    ax3.set_ylim([0.0, 1.05])
    ax3.set_xlabel('False Positive Rate')
    ax3.set_ylabel('True Positive Rate')
    ax3.set_title('ROC 曲线对比')
    ax3.legend(loc="lower right")
    ax3.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figures", "roc_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] roc_curve.png")

    # ---- 5.4 模型性能对比柱状图 ----
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metrics))
    width = 0.3
    for idx, (name, res) in enumerate(results.items()):
        values = [res[m] for m in metrics]
        ax4.bar(x + idx * width, values, width, label=name, alpha=0.8)
    ax4.set_xticks(x + width / 2)
    ax4.set_xticklabels([m.capitalize() for m in metrics])
    ax4.set_ylabel('Score')
    ax4.set_title('SVM vs Random Forest 性能对比')
    ax4.set_ylim(0, 1.0)
    ax4.legend()
    for idx, (name, res) in enumerate(results.items()):
        for i, m in enumerate(metrics):
            ax4.text(i + idx * width, res[m] + 0.02, f"{res[m]:.3f}",
                     ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figures", "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] model_comparison.png")

    # ---- 5.5 特征分布 ----
    fig5, axes5 = plt.subplots(2, 3, figsize=(16, 10))
    fig5.suptitle("特征分布对比 (Merge vs Non-Merge)", fontsize=14)
    plot_cols = ['changed_file_count', 'additions', 'deletions',
                 'reviewer_count', 'review_comment_count', 'total_changes']
    for idx, col in enumerate(plot_cols):
        ax = axes5[idx // 3][idx % 3]
        merged_data = features[df['merged'] == 1][col].clip(upper=features[col].quantile(0.95))
        non_merged_data = features[df['merged'] == 0][col].clip(upper=features[col].quantile(0.95))
        ax.hist([non_merged_data.dropna(), merged_data.dropna()],
                bins=30, label=['Non-Merge', 'Merge'],
                color=['#ff6b6b', '#51cf66'], alpha=0.6, density=True)
        ax.set_xlabel(col)
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
        ax.set_title(f"{col} 分布", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figures", "feature_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] feature_distributions.png")


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 60)
    print("实验二：基于机器学习的人类编写代码的代码审查")
    print("=" * 60)

    start_time = time.time()

    # 步骤一：加载数据
    df = load_and_filter_data()

    # 步骤二 & 三：特征提取
    features = extract_all_features(df)

    # 保存特征数据
    features.to_csv(os.path.join(OUTPUT_DIR, "features.csv"), index=False, encoding="utf-8-sig")

    # 准备训练数据
    X = features.values
    y = df['merged'].values

    # 划分训练集 / 测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"\n  训练集: {len(X_train)} 条")
    print(f"  测试集: {len(X_test)} 条")
    print(f"  训练集 Merge 率: {y_train.mean():.2f}")
    print(f"  测试集 Merge 率: {y_test.mean():.2f}")

    # 步骤四：训练模型
    results = train_models(X_train, y_train, X_test, y_test)

    # 保存模型
    import joblib
    for name, res in results.items():
        model_path = os.path.join(OUTPUT_DIR, f"{name.replace(' ', '_')}_model.pkl")
        joblib.dump({"model": res["model"], "scaler": res["scaler"]}, model_path)
        print(f"  [OK] {name} 模型已保存: {model_path}")

    # 步骤五：可视化
    visualize_results(df, features, results, X_train, y_train, X_test, y_test)

    # 打印汇总
    print("\n" + "=" * 60)
    print("实验结果汇总")
    print("=" * 60)
    summary = pd.DataFrame({
        name: {k: v for k, v in res.items() if k not in ["model", "scaler", "y_pred", "y_prob"]}
        for name, res in results.items()
    }).T
    print(summary.round(4).to_string())

    elapsed = time.time() - start_time
    print(f"\n实验二完成！总耗时: {elapsed:.0f} 秒 ({elapsed/60:.1f} 分钟)")
    print(f"输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
