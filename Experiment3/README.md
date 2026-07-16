# 实验三：基于深度学习的人类编写代码的代码审查

## 项目结构

```
2023112265-Experiment3/
├── README.md
├── src/
│   ├── experiment3.py              # CodeBERT Merge Prediction + CodeT5 Review Generation
│   ├── experiment3_code2vec.py     # Code2Vec 代码表示学习 + CodeBERT 对比
│   └── show_c2v_sample.py          # Code2Vec 向量样例输出脚本
├── results/                        # 实验结果（模型、图表、日志）
├── report/                         # 实验报告
└── docs/                           # 文档
```

## 运行环境

- Python 3.10+
- PyTorch（GPU 推荐）
- Transformers
- tree-sitter + tree-sitter-go
- scikit-learn, pandas, numpy, matplotlib

## 运行步骤

### 1. CodeBERT Merge Prediction + Review Comment Generation

```bash
python src/experiment3.py
```

### 2. Code2Vec + CodeBERT 对比

```bash
python src/experiment3_code2vec.py
```

### 3. Code2Vec 样例输出

```bash
python src/show_c2v_sample.py
```

## 实验结果

- CodeBERT Merge Prediction F1 Score: 0.813
- Code2Vec Merge Prediction F1 Score: 0.605
- SVM F1 Score: 0.736
- Random Forest F1 Score: 0.748
