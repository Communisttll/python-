# 应用部署与使用

## 当前机器启动

在 PowerShell 中执行：

```powershell
Set-Location D:\SQL\research-compass
.\scripts\start-app.ps1
```

浏览器打开 `http://127.0.0.1:8008`。终端保持运行；结束应用按 Ctrl+C。脚本同时检查并启动项目 PostgreSQL，已运行时沿用原进程。

查看数据库时另开终端执行：

```powershell
.\scripts\start-pgadmin.ps1
```

使用 pgAdmin 4 左侧“数据库课程设计”分组中的项目连接。PostgreSQL 监听 `127.0.0.1:55433`，数据库 `research_compass`，用户 `compass_owner`。现有数据库已经初始化，无需重新导入。

应用仅在本机运行。数据、pgAdmin 配置、浏览器缓存、会话密钥和临时文件均保存在项目 `.runtime` 内，该目录不进入版本控制。原课程材料不作修改。

## 运行环境

| 项目 | 当前使用 |
| --- | --- |
| 数据库与管理工具 | PostgreSQL 18.6、pgAdmin 4 |
| 后端 | Python、Flask 3.1.3、psycopg 3.3.4 |
| 前端 | HTML、CSS、原生 JavaScript；无需前端构建 |
| Python | `D:\Program Files (x86)\PostgreSQL\pgAdmin 4\python\python.exe` |
| PostgreSQL 程序目录 | `D:\Program Files (x86)\PostgreSQL\bin` |
| 页面 | `app/templates/index.html`、`app/static` |
| 服务端 | `app/server.py` |

当前机器复用 pgAdmin 随附的已安装 Python 依赖，没有安装新环境。更换已有 Python 时，可运行 `start-app.ps1 -Python <解释器路径>`。

在另一台机器使用独立环境时，将虚拟环境和包缓存放在项目中：

```powershell
$env:TEMP = Join-Path (Get-Location) '.runtime\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path (Get-Location) '.runtime\pip-cache'
$env:PYTHONDONTWRITEBYTECODE = '1'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

新建空数据库时先按 [数据库运行说明](05-database-runbook.md) 的顺序，在 pgAdmin Query Tool 执行 01—04 SQL。这里不把演示数据作为每次启动动作，避免覆盖已有业务数据。

`COMPASS_PG_BIN` 可指定已有 libpq 程序目录，`COMPASS_DATABASE` 指定同一项目实例内的数据库名，`COMPASS_PORT` 指定应用端口。默认值已适配当前机器。

## 演示账户

所有账户初始演示密码为 `Compass2026!`，资料均为构造数据。

| 角色 | 登录名 | 主要场景 |
| --- | --- | --- |
| 学生 | `student_lin` | 统计能力待审，可完整演示补充、审核与提升 |
| 其他学生 | `student_chen`、`student_zhou`、`student_xu`、`student_su` | 不同能力结构与推荐结果 |
| 导师 | `mentor_zhang` | 数据工程机会；初始可看林予安的画像摘要与课程 |
| 其他导师 | `mentor_du`、`mentor_gu` | 不同研究方向与授权范围 |
| 管理员 | `admin` | 材料审核、标签目录、策略版本和账户 |

登录页的快速体验按钮实际调用登录接口。服务端从登录会话确定身份，浏览器提交的学生或导师编号不能替换当前身份。

## 学生流程

1. **成长概览** 显示最近一次正式推荐的分数和缺口。优先展示本次会话选过的有效目标，否则从正式排序中找首个有差距的机会。八维雷达图的前四项取同类已审核标签的平均等级，后四项按证据、经历、兴趣和覆盖度换算。各项以 5 分封顶，推荐仍按具体机会要求计分。
2. **我的经历**：新增、编辑课程、竞赛和科研经历。已有证据引用的经历不能直接删除；修改经历会让相关能力重新进入待审状态。
3. **能力与兴趣**：申报 1—5 级能力，引用自己的经历或写明自主材料；查看审核意见。兴趣优先级为 1—5，设为 0 表示取消选择。
4. **为我推荐** 按导师、课题、竞赛筛选。彩色分段与下方数值表示加权贡献。点“查看推荐依据”可核对原始分、权重、标签与证据，也可以留下反馈。
5. **成长路线试算** 首先读取当前有效目标和策略。点等级或调整滑块即可看到试算分数和排名。“按要求补齐”会填入仍有缺口的等级，“恢复当前画像”会清除假设。试算期间若要求、画像或策略变化，页面会放弃过期的假设并提示核对。过期目标不能继续试算。试算使用只读事务，不生成快照或正式推荐。
6. **画像历史** 选择版本，先看标签及数量变化，再展开“比较两版机会得分与策略”。新快照在 JSON 中保存当时的标签库大小与计算版本。缺少分母的旧快照只显示已审核数量，保留八轴位置，广度标为“—”。新增较低等级的标签会拉低类内平均值，具体机会的分数仍可能提高。
7. **隐私授权**：按导师分别开放画像摘要、课程、竞赛或科研经历，可设置到期时间；取消全部范围即撤销。

材料审核和兴趣调整之后，点击“刷新正式推荐”才会生成新的正式批次。旧结果保留生成时的标题、标签要求、证据和权重。新版还冻结简介与截止时间，若旧版没有保存简介，页面会明确标记“当前简介”。

## 导师与管理员流程

导师可维护研究资料、创建自己的课题、发布或关闭机会，并配置能力要求。只能修改自己发布的机会和指导的课题。获授权的学生显示在“授权学生”中；未开放画像摘要时，以“授权学生 #编号”显示，姓名不随单项经历授权自动开放。

管理员核对能力材料并写审核意见，维护四类标签、课程、竞赛和课题目录；创建学生或导师账户、启用或停用账户。推荐策略每次以新版本启用，历史权重不原地改写。反馈统计分别显示浏览事件次数和每位学生对同一机会的最近态度。

## 账户信息（所有角色）

点击右上角头像进入「账户信息」页。左侧显示头像、姓名、角色与账户信息，右侧按角色显示可编辑字段：学生为学号、专业、年级与个人介绍；导师为教师编号、院系或单位、职称与研究方向介绍；管理员只维护姓名与头像。头像支持点选或拖拽 JPG、PNG、WebP，前端居中裁成正方形并压缩到 256px 后上传，文件保存在 `app/static/uploads/avatars/`，删除该文件即回到占位头像。保存后顶栏与概览头像同步更新，登录名不可修改。

## 管理员的画像与反馈页面

- **画像宽表**：直接读取视图 `v_student_portrait`，按学生列出经历计数、已审核能力数量、平均等级与兴趣方向，可打开单个学生的画像详情查看八维雷达图、能力与证据份数。
- **反馈日志** 按时间倒序统计最近最多 60 条事件。机会管理中的浏览量按累计事件统计，感兴趣人数按每名学生最近的有效表态统计。反馈不会自动改变策略权重。

## 验证与复现

数据库业务测试：

```powershell
.\scripts\test-app.ps1
```

测试在同一个 D 盘项目集群中创建临时数据库 `compass_test_<进程号>`，导入 01—04 SQL 后完成业务验证，最后删除该测试库并核对正式库全表行数不变。执行记录见 [validation.txt](../tests/validation.txt)。

浏览器检查使用已经安装的 Node.js、Playwright 与 Chrome。把 Node 可执行文件路径设为 `COMPASS_NODE`，将已安装 Playwright 的模块目录设为 `NODE_PATH`，执行：

```powershell
& 'D:\Program Files (x86)\PostgreSQL\pgAdmin 4\python\python.exe' -B tests\run_browser_check.py
```

浏览器检查在独立测试库与 `127.0.0.1:8009` 测试服务上执行。一次性浏览器配置随测试结束自动释放。验证记录见 [browser-validation.txt](../tests/browser-validation.txt)，截图见 [output/app](../output/app)。

| 已验证的业务 | 结果 |
| --- | --- |
| 三种角色登录与角色限制 | 通过 |
| 学生课程证据 → 管理员通过 → 正式推荐 78.86 → 96.00 | 通过 |
| 被引用的课程成绩修改为 0，相关能力重新待审 | 通过 |
| 试算前后全表行数及工作台完整响应一致 | 通过 |
| 旧画像、旧策略、旧推荐理由不随新操作改变 | 通过 |
| 未授权导师、他人经历和他人推荐禁止访问 | 通过 |
| 授权按资料范围开放，撤销后直接访问失效 | 通过 |
| 机会发布、关闭、历史解释、浏览与兴趣反馈 | 通过 |
| 新账户建立、停用与策略版本启用 | 通过 |
| 目标改名、要求升级、超过截止日及历史简介保留 | 通过 |
| 标签库扩容后旧快照保留原有分母 | 通过 |
| 浏览器完整流程、窄屏试算、管理员宽表与三角色切换账户 | 通过 |

## 本地提交与远端仓库

源码、SQL、模型、文档、测试记录和正式展示素材进入 Git；`.runtime`、虚拟环境、会话密钥、数据库文件和工具缓存均已排除。

本项目已有规划、模型与数据库阶段提交，本阶段补充应用与正式演示素材。用户提供的远端为 `https://github.com/Communisttll/python-`，课程设计使用独立 `research-compass` 分支，保留远端原 `main` 分支的 Python 作业。

项目分支已推送并比对远端提交。获取课程设计时请指定分支：

```powershell
git clone --branch research-compass --single-branch https://github.com/Communisttll/python-.git research-compass
```

题库原文要求 Gitee，本次按照用户提供的 GitHub 仓库交付；平台差异在规划和验收索引中明确记录。推送后用 `git ls-remote origin refs/heads/research-compass` 与本地提交编号比对。
