# 实验七：VSCode 代码审查插件

## 结构

```
experiment7/
├── backend/
│   ├── app.py              # Flask API 服务
│   └── requirements.txt
├── extension/
│   ├── package.json
│   ├── tsconfig.json
│   └── src/
│       ├── extension.ts    # 插件主入口
│       ├── panel.ts        # 侧边栏 UI
│       └── api.ts          # HTTP 客户端
├── benchmark.py            # 性能测试脚本
├── architecture.drawio     # 架构图
└── report/
    └── 2023112265-Lab7-Report.pdf
```

## 运行

1. `python backend/app.py` 启动后端
2. `cd extension && npm install && npx tsc` 编译插件
3. VSCode F5 调试
