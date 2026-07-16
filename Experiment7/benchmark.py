"""
插件性能基准测试：测试各模型的推理时间
用法：
  1. 确保 python experiment7/backend/app.py 在运行
  2. 新开一个 PowerShell 跑: python experiment7/benchmark.py
"""
import requests, json, time, statistics

BASE_URL = "http://localhost:5000"
# 测试用的代码样本（模拟不同大小）
CODE_SAMPLES = {
    "small": 'package main\nimport "fmt"\nfunc main() { fmt.Println("hello") }',
    "medium": '\n'.join([f'func test{i}() {{ return i }}' for i in range(50)]),
    "large":  '\n'.join([f'func test{i}(x int) string {{ if x > 0 {{ return "ok" }}; return "no" }}' for i in range(200)]),
}

MODELS = [
    ("svm", "SVM"),
    ("rf", "Random Forest"),
    ("codebert", "CodeBERT"),
    ("llm", "qwen3.7-plus"),
]

def test_model(model_key, model_name, code, label):
    times = []
    for i in range(3):  # 每个跑3次取平均
        t0 = time.time()
        try:
            r = requests.post(f"{BASE_URL}/api/predict", json={
                "code": code, "title": "benchmark test",
                "description": "performance testing", "model": model_key
            }, timeout=60)
            elapsed = time.time() - t0
            data = r.json()
            times.append(elapsed)
            pred = data.get("prediction", "ERR")
            print(f"  [{model_name}] {label} #{i+1}: {pred} ({elapsed:.3f}s)")
        except Exception as e:
            print(f"  [{model_name}] {label} #{i+1}: ERROR - {str(e)[:40]}")
    if times:
        avg = statistics.mean(times)
        print(f"  >> [{model_name}] {label} 平均: {avg:.3f}s")
        return avg
    return None

print("=" * 60)
print("插件性能基准测试")
print("=" * 60)

# 先检查后端
try:
    s = requests.get(f"{BASE_URL}/api/status", timeout=5).json()
    print(f"后端状态: {s.get('device', 'unknown')}")
except Exception as e:
    print(f"后端未启动! 请先运行 python experiment7/backend/app.py")
    exit(1)

results = {}

for model_key, model_name in MODELS:
    print(f"\n--- {model_name} ---")
    model_times = []
    for label, code in CODE_SAMPLES.items():
        t = test_model(model_key, model_name, code, label)
        if t is not None:
            model_times.append(t)
    if model_times:
        results[model_name] = {
            "avg": statistics.mean(model_times),
            "min": min(model_times),
            "max": max(model_times),
        }
        print(f"  [{model_name}] 总体平均: {results[model_name]['avg']:.3f}s")

print("\n" + "=" * 60)
print("性能测试结果汇总")
print("=" * 60)
print(f"{'模型':20s} {'平均耗时':>10s} {'最慢':>10s} {'最快':>10s}")
print("-" * 50)
for model_name, stats in results.items():
    print(f"{model_name:20s} {stats['avg']:8.3f}s {stats['max']:8.3f}s {stats['min']:8.3f}s")
