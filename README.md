# EP09 · 上下文优化

比较滑动窗口、旧工具结果压缩和摘要如何改变发送给模型的历史。

本标签是从 Python 迁移代码整理的教学快照。[项目总览和完整配置](https://github.com/newdaysayhello951/agent_rust2py/blob/main/README.md)。

## 运行

首次运行时，从 [配置模板](.env.example) 创建 `.env` 并填写模型凭据。已有配置可继续使用。

```powershell
python -m agent_port ep09 agent "请计算 19 × 23" --context-strategy compact --trace
```

阅读 [本集实现](agent_port/ep09.py) 和 [本集测试](tests/test_ep09.py)。用 `git diff ep08 ep09` 对照上一集。

```powershell
python -m unittest discover -s tests -p test_ep09.py -v
```
