# Python AI Agent 实战

从 [Rust AI Agent 教程](https://github.com/solenovex/rust-ai-agent) 迁移而来的 Python 项目。它从模型 API 调用开始，逐步加入工具调用、文件和网页检索、会话、长期记忆、代码沙箱和多 Agent 协作。项目保留了 `ep04` 到 `ep15` 的独立入口，方便逐集运行和比较。Python 中的 `ep15` 对应上游的 [`interactive-terminal` 标签](https://github.com/solenovex/rust-ai-agent/tree/interactive-terminal)。

## 先跑起来

从项目根目录运行。建议使用 Python 3.11 或更新版本。在没有 `.env` 的情况下，从模板创建一份，再填入你使用的模型服务的 API Key、地址和模型名。模板预填了 SDU 网关和 DeepSeek 模型名。

```powershell
Copy-Item .env.example .env
python -m agent_port ep04 chat "你好，请介绍一下自己。"
python -m agent_port ep14 transfer --trace
python -m agent_port ep15
```

已经有 `.env` 时，直接检查现有配置即可。模型和可选工具的配置项见 [`.env.example`](.env.example)。网页搜索、向量检索、视觉识别和 GAIA 使用各自的入口或配置，按要测试的功能启用即可。

进入 EP15 后，输入 `/help` 查看命令。可以先问「请计算 1234 × 5678 再加 90」，再用 `/history 6` 看主助手有没有把问题交给数学专家、计算器收到了什么参数、返回了什么。

### 启用代码沙箱

在项目根目录，用 Docker 或 Podman 构建 EP13 镜像。Windows 上如果 Docker 装在 WSL 里，可在当前项目目录使用第二条构建命令。

```powershell
docker build -t localhost/ai-agent-sandbox:latest -f sandbox/Containerfile sandbox
# 使用 WSL 中的 Docker 时
wsl --exec docker build -t localhost/ai-agent-sandbox:latest -f sandbox/Containerfile sandbox
```

```powershell
$env:CODE_EXECUTION = 'docker'
python -m agent_port ep13 sandbox --trace
```

使用 Podman 时，把构建命令里的 `docker` 换成 `podman`，并设置 `CODE_EXECUTION=podman`。在终端看到待执行代码时，输入 `y` 同意。默认示例会用 Python 和 Bash 两种方式计算 1 到 100 的平方和。生成的文件会出现在宿主机的 `workspace` 目录。

### 启动配套记账服务

在一个终端启动 API，在另一个终端调用 EP06。API 和 MCP 端使用同一个 `EXPENSE_API_KEY`。

```powershell
python -m agent_port.expense_api --port 3000
```

```powershell
python -m agent_port ep06 mcp
python -m agent_port ep06 agent "查询 2026 年 7 月 Food 类别的账目和合计。" --trace
```

## 按章节复盘

可以直接在 GitHub 打开某一集的标签看代码，也可以在本地用 `git switch --detach ep08` 检出对应版本。学完一集后，用 `git switch --detach ep09` 进入下一集，或用 `git switch main` 回到完整项目。各标签从此次 Python 迁移代码整理成可独立运行的教学快照。

| 标签 | 这一集新增什么 |
|---|---|
| [EP04](https://github.com/newdaysayhello951/agent_rust2py/tree/ep04) | 模型调用和结构化计划 |
| [EP05](https://github.com/newdaysayhello951/agent_rust2py/tree/ep05) | 工具调用和 Agent 循环 |
| [EP06](https://github.com/newdaysayhello951/agent_rust2py/tree/ep06) | MCP 与记账 API |
| [EP07](https://github.com/newdaysayhello951/agent_rust2py/tree/ep07) | 执行轨迹 |
| [EP08](https://github.com/newdaysayhello951/agent_rust2py/tree/ep08) | 文件和网页 RAG |
| [EP09](https://github.com/newdaysayhello951/agent_rust2py/tree/ep09) | 上下文优化 |
| [EP10](https://github.com/newdaysayhello951/agent_rust2py/tree/ep10) | 会话与用户确认 |
| [EP11](https://github.com/newdaysayhello951/agent_rust2py/tree/ep11) | 长期任务记忆 |
| [EP12](https://github.com/newdaysayhello951/agent_rust2py/tree/ep12) | 计划、反思和重新规划 |
| [EP13](https://github.com/newdaysayhello951/agent_rust2py/tree/ep13) | Python 和 Bash 沙箱 |
| [EP14](https://github.com/newdaysayhello951/agent_rust2py/tree/ep14) | 多 Agent 协作 |
| [EP15](https://github.com/newdaysayhello951/agent_rust2py/tree/ep15) | 交互终端 |

### EP04 · 模型 API 和结构化输出

程序把 `system`、`user` 等角色的消息发给模型，读取普通回复或流式片段。学习计划可以要求按 JSON 返回目标、步骤、难度和预计时间，Python 再对返回字段做校验。计划里的工具提示是一项数据，工具执行从 EP05 接入。 [计划输出与校验](agent_port/ep04.py)

### EP05 · 工具调用与 Agent 循环

应用把工具名、用途和参数格式发给模型。模型提出请求后，Python 按名称找到真实函数，执行后用调用 ID 将结果送回模型。比如模型请求计算 `6 × 7`，计算器返回 `42`，模型再根据结果回答。一个用户任务可以经过多轮请求模型和调用工具，程序用步数上限控制执行。 [工具循环](agent_port/ep05.py)

### EP06 · MCP、HTTP 和业务校验

模型提出记账工具请求，Agent 通过 MCP 调用工具，工具再访问记账 HTTP API。账目包含 UUID、描述、金额、类别和日期。Python 示例把账目存在服务进程的内存里，重启后重新加载示例数据。

典型失败是把「测试咖啡」直接当作 UUID 交给更新接口。正确流程是先按日期和描述找到唯一账目，再用返回的 UUID 更新。接口失败时，最终回答也应如实报告失败。模型网关的 `429` 和工具参数错误发生在不同层，日志可以帮助定位。 [记账 API](agent_port/expense_api.py) · [更新结果核对](agent_port/ep06.py)

### EP07 · 执行轨迹和评测

一次任务有自己的 `execution_id`。用户消息、工具调用、工具结果和最终回答分别记录成事件，带有作者和时间。用计算器执行 `1 ÷ 0` 时，可以同时看到工具状态为失败、模型成功向用户解释原因。`--trace` 将这类记录打印到终端。GAIA 提供另一种评测方式，可在同一批题目上观察模型使用工具前后的表现。 [事件结构](agent_port/ep07.py) · [GAIA](agent_port/gaia.py)

### EP08 · 文件、网页检索和 RAG

- **文件工具**。Agent 可以列目录、解压 ZIP、读取文本或 CSV，或把图片交给已配置的视觉模型。读哪些文件由模型选择，Python 检查它们是否在指定范围内。
- **网页搜索**。EP08 的网页查询使用 Bing RSS。需要时模型可以调整查询词。搜索返回候选资料，检索只能从已经取回的资料中筛选。
- **RAG**。把同一来源的文本分成约 500 字符一块、重叠 50 字符，对问题和文本块生成向量，再按余弦相似度选出最相关的前 3 段。网页片段保留标题和来源链接。
- **两种入口**。`ep08 rag` 会输出检索命中的片段和分数。在 Agent 流程里，较长的网页搜索结果才会触发筛选，短结果可以直接回传，由模型继续组织答案。

[RAG 入口](agent_port/ep08.py) · [向量排序和切块](agent_port/knowledge_base.py) · [文件读取](agent_port/file_explorer.py)

### EP09 · 上下文优化

工具和对话越跑越多，每次发给模型的历史也会变长。项目有三种做法。滑动窗口保留近期消息。工具结果压缩把较早且成功的读文件、网页搜索结果改成短记录。摘要将更早的任务过程提炼成几句话，再和新的消息一起发送。自动模式先尝试压缩工具结果，仍然太长时再做摘要。旧全文如果被压成「已读取」，后续要核对原文里的数字时可以重新打开文件。 [上下文策略](agent_port/ep09.py)

### EP10 · 多轮会话和用户确认

`session_id` 表示一段聊天，`execution_id` 表示其中一次任务执行。用户继续追问时，程序会把需要的历史和新问题一起发送。删除文件或账目等操作需要在终端确认，拒绝也会形成一条工具结果。 [会话管理和确认逻辑](agent_port/ep10.py)

### EP11 · 长期任务记忆

保存时，程序把一次任务的实际过程提炼为问题摘要、解决方法、答案和结果判断，并写进 SQLite。检索时，用新问题的向量与历史**任务摘要**的向量对比。命中后，再把那条经验的方法和答案带回当前任务。默认相似度门槛为 0.40，低于门槛就继续处理当前问题。该版本默认使用 `task_memories.db`，可通过 `--memory-db` 指定别的文件。 [记忆结构和检索](agent_port/ep11.py)

### EP12 · 计划、反思和重新规划

`create_tasks` 让模型提交任务清单和进度，`reflection` 让模型记录当前问题和下一步方向，`final_answer` 用于提交最后结果。当反思写明 `need_replan=true`，程序会要求先成功提交新计划，才放行其他工具。遇到错误以后选择什么替代方案，由模型根据实际结果决定。 [计划和重新规划](agent_port/ep12.py)

### EP13 · 沙箱执行、审批和文件共享

模型生成 Python 代码或 Bash 命令，用户确认后，宿主程序才把它交给容器执行。输出和异常会回到模型。同一任务里的 Python 调用可使用前一次留下的变量。宿主和容器共享 `/workspace` 对应的目录，任务结束后可以在宿主机上读生成的文件。

配置 `UPLOAD_ROOT` 后可以将指定目录中的文件复制进容器。配置 `SKILLS_DIR` 后，技能目录会另外只读挂载到 `/skills`。模型先收到技能简介，需要时再读取正文。容器保持断网，代码可通过专用接口让宿主代查 Wikipedia 历史版本。 [沙箱工具](agent_port/ep13.py) · [容器运行器](sandbox/runner.py)

### EP14 · 工作流、委派和交接

多个 Agent 可以使用同一个模型，分别配置角色说明、工具和可见记录。

| 模式 | 工作方式 |
|---|---|
| `sequential` | 研究员、写作者和编辑按顺序工作，下一步拿到前面的记录。 |
| `parallel` | 各分支获得同一份起始记录的副本，同时运行，最后合并新增事件。 |
| `loop` | 写作者和评审员反复工作。评审模型给分，Python 按 85 分门槛和轮数上限决定结束。 |
| `composite` | 把研究、并行分析、循环修订、编辑接成一条流程。 |
| `agent-tool` | 协调员开独立子会话委派工作，收到结果后由协调员回答。配置沙箱后，编码专家可以在用户确认后执行代码。 |
| `transfer` | 当前 Agent 提议交接，程序校验后让专家在原会话继续工作，由专家回答用户。 |

[工作流实现](agent_port/multi_agent.py) · [六种演示](agent_port/ep14.py)

### EP15 · 一套可交互的终端

通过 `python -m agent_port ep15` 启动。主助手处理文件、账目、计划等任务，也可把问题交给研究、数学或编码专家。EP14 的独立工作流演示依旧从 `ep14` 入口运行。EP15 默认使用 `.study-agent/memory.db` 存放长期任务记忆。

| 命令 | 用途 |
|---|---|
| `/agents`、`/tools` | 查看角色、交接目标或工具 |
| `/history 6`、`/status` | 查看近六条事件或当前会话状态 |
| `/new`、`/remember` | 开始空白会话或保存当前会话的任务经验 |
| `/help`、`/quit` | 查看帮助或退出 |

[EP15 交互终端](agent_port/ep15.py)

## 测试与验证

```powershell
python -m unittest discover -s tests -q
python -m unittest discover -s tests -p test_ep14.py -v
```

迁移时的全量回归为 **81 项测试通过**。实测包括 EP13 的 Python 和 Bash 独立核对平方和、EP14 的专家交接和工作流，以及 EP15 的沙箱审批、查看历史、新会话和 SQLite 记忆检索。GitHub 真实查询实测遇到公开 API 限流，编码委派和图表执行用明确标注的测试数据跑通。需要时可配置 `GITHUB_TOKEN`。

这份迁移覆盖教程主线，Python 沙箱中的 Wikipedia 历史版本查询和上游可单独启动的 Wikipedia MCP 服务是两个入口。 [Rust 的独立 Wikipedia MCP 服务](https://github.com/solenovex/rust-ai-agent/blob/interactive-terminal/src/bin/wikipedia_mcp_server.rs)
