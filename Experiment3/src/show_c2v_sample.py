import sys, json, torch
sys.path.insert(0, "D:/" + chr(0x5927) + chr(0x4E09) + chr(0x4E0B) + "/softwaresummer/lab1")
from experiment3_code2vec import extract_code_from_diff, extract_ast_paths, encode_paths, Code2VecModel, DEVICE
import pandas as pd

base = "D:/" + chr(0x5927) + chr(0x4E09) + chr(0x4E0B) + "/softwaresummer/lab1"
out = []
pr_id = 140141
df = pd.read_csv(base + "/output/pr_data_all.csv")
row = df[df["pr_id"] == pr_id].iloc[0]
with open(base + "/output/pr_data_all.json", encoding="utf-8") as f:
    raw = json.load(f)
diff = {r["pr_id"]: r.get("diff_text", "") for r in raw}.get(pr_id, "")
code = extract_code_from_diff(diff)
paths = extract_ast_paths(code)
out.append(f"=== PR #{pr_id}: {row['title']} ===")
out.append(f"提取路径数: {len(paths)}")
out.append("")
out.append("--- AST 路径样例（前5条）---")
for i, (s, pt, e) in enumerate(paths[:5]):
    pstr = " -> ".join(pt[:6])
    if len(pt) > 6: pstr += " -> ..."
    out.append(f"  路径{i+1}: [{s}] -> {pstr} -> [{e}]")
out.append("")
out.append("--- 提取的代码片段（前300字符）---")
out.append(code[:300])
out.append("")
token_vocab, path_vocab = {"<PAD>":0,"<UNK>":1}, {"<PAD>":0,"<UNK>":1}
for s,pt,e in paths:
    if s not in token_vocab: token_vocab[s]=len(token_vocab)
    if e not in token_vocab: token_vocab[e]=len(token_vocab)
    for p in pt:
        if p not in path_vocab: path_vocab[p]=len(path_vocab)
model = Code2VecModel(len(token_vocab), len(path_vocab)).to(DEVICE)
recs = encode_paths([{"pr_id":pr_id,"paths":paths,"label":1}], token_vocab, path_vocab)
r = recs[0]; n = min(len(r["paths"]), 100)
with torch.no_grad():
    st = torch.tensor([p[0] for p in r["paths"][:n]], dtype=torch.long).unsqueeze(0).to(DEVICE)
    ps = torch.tensor([p[1] for p in r["paths"][:n]], dtype=torch.long).unsqueeze(0).to(DEVICE)
    en = torch.tensor([p[2] for p in r["paths"][:n]], dtype=torch.long).unsqueeze(0).to(DEVICE)
    mk = torch.ones(1, n, device=DEVICE)
    logits, att = model(st, ps, en, mk)
    se = model.token_embedding(st); ee = model.token_embedding(en)
    pe = model.path_embedding(ps)          # (1, n, L, Pd)
    B, N, L, Pd = pe.shape
    plo, _ = model.path_lstm(pe.view(B*N, L, Pd))  # (B*N, L, Pd) -> (B*N, L, Pd)
    pv = plo[:, -1, :].view(B, N, -1)      # (B, N, Pd)
    pr = torch.cat([se, pv, ee], dim=-1)   # (B, N, D+D+Pd)
    cv = torch.sum(att.unsqueeze(-1) * pr, dim=1)[0].cpu().numpy()
    prob = torch.softmax(logits, dim=-1)
    pred = "MERGE" if logits.argmax().item() == 1 else "NOT_MERGE"
out.append("--- 生成的代码向量（前8维） ---")
out.append("  [" + ", ".join(f"{v:.4f}" for v in cv[:8]) + ", ... (320维)]")
out.append(f"  向量类型: float32 | 设备: {DEVICE}")
out.append("")
topk = att[0].argsort(descending=True)[:3]
out.append("--- 注意力权重最高的3条路径 ---")
for rk, idx in enumerate(topk):
    s, pt, e = paths[idx.item()]
    out.append(f"  第{rk+1}名 (权重={att[0,idx].item():.4f}): [{s}] -> ... -> [{e}]")
out.append("")
out.append(f"--- 分类结果 ---")
out.append(f"  预测: {pred}")
out.append(f"  Merge置信度: {prob[0,1].item():.4f}")
out.append(f"  Non-Merge置信度: {prob[0,0].item():.4f}")
with open("C:/Users/51003/c2v_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("OK -> C:/Users/51003/c2v_output.txt")
