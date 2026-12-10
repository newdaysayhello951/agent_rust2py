# EP13 · Python 和 Bash 沙箱

先查看模型准备执行的代码，再确认是否交给容器运行。

本标签是从 Python 迁移代码整理的教学快照。[项目总览和完整配置](https://github.com/newdaysayhello951/agent_rust2py/blob/main/README.md)。

## 运行

首次运行时，从 [配置模板](.env.example) 创建 `.env` 并填写模型凭据。已有配置可继续使用。

```powershell
python -m agent_port ep13 sandbox --trace
```

先用 Docker 或 Podman 构建 `localhost/ai-agent-sandbox:latest`，构建文件为 `sandbox/Containerfile`，上下文目录为 `sandbox`。再将 `CODE_EXECUTION` 设置为 `docker` 或 `podman`。

阅读 [本集实现](agent_port/ep13.py) 和 [本集测试](tests/test_ep13.py)。用 `git diff ep12 ep13` 对照上一集。

```powershell
python -m unittest discover -s tests -p test_ep13.py -v
```
