# PostgreSQL 数据库运行与验证

数据库核心已落地，使用 PostgreSQL 18.6 和 pgAdmin 4。项目库包含 23 张业务表、34 条外键、3 个视图、1 个审核触发器和 4 个业务函数。

## 打开项目数据库

在项目根目录运行：

```powershell
.\scripts\start-database.ps1
.\scripts\start-pgadmin.ps1
```

在 pgAdmin 4 展开 **数据库课程设计 → Research Compass 项目数据库 → Databases → research_compass**，打开 Query Tool。项目专用连接已经注册，当前也已在查询工具中成功查询推荐结果。

| 项目 | 值 |
| --- | --- |
| 主机 | 127.0.0.1 |
| 端口 | 55433 |
| 数据库 | research_compass |
| 用户 | compass_owner |
| 业务 schema | compass |
| PostgreSQL 程序 | D:\Program Files (x86)\PostgreSQL\bin |
| 数据目录 | D:\SQL\research-compass\.runtime\pgdata |

本地课程实例仅监听 127.0.0.1，连接使用本地 trust 配置。pgAdmin 的项目连接配置为 [pgadmin-servers.json](../database/pgadmin-servers.json)，passfile 由启动脚本在项目内创建。

PostgreSQL 数据、临时文件、日志、pgAdmin 配置与桌面缓存均位于项目 `.runtime`。启动脚本分别设置 APPDATA、LOCALAPPDATA、TEMP、TMP，并通过 `--user-data-dir` 指定 pgAdmin 桌面缓存位置。

## 初始化顺序

以下脚本用于新建的空项目数据库，可以在 pgAdmin 4 Query Tool 中依次执行：

1. [01-schema.sql](../database/01-schema.sql)：23 张表、主外键、唯一性、业务 CHECK 和索引。
2. [02-objects.sql](../database/02-objects.sql)：实时画像、授权视图、审核触发器与画像快照。
3. [03-recommendation.sql](../database/03-recommendation.sql)：评分函数、推荐批次和排名视图。
4. [04-demo-data.sql](../database/04-demo-data.sql)：演示数据和第一轮推荐。
5. [05-verify.sql](../database/05-verify.sql)：核心业务验证，结束时回滚测试变更。

当前项目数据库已经完成以上初始化，无需再次导入。日常查看使用 [06-demo-queries.sql](../database/06-demo-queries.sql)。

### 既有数据库升级

本机已在同一事务中更新两个函数，原有业务数据保持不变。为其他已安装的旧库升级时，在 pgAdmin 4 的查询工具里仅选中并执行 [02-objects.sql](../database/02-objects.sql) 中的 `CREATE OR REPLACE FUNCTION compass.fn_create_profile_snapshot` 和 [03-recommendation.sql](../database/03-recommendation.sql) 中的 `CREATE OR REPLACE FUNCTION compass.fn_score_profile` 两段完整定义，每段从 CREATE 到函数末尾的双美元符结束。保留表、触发器以及原有快照。

新快照额外保存 `catalog_size` 与 `axis_version`，新评分解释包括生成时的简介与截止时间。旧版本缺少这些字段时由界面明确提示。用 [演示查询](../database/06-demo-queries.sql) 中的“核对同一课题”语句比较林予安的各版得分。只做试算时，查询结果行数保持不变。

## 评分与演示场景

演示数据包含 5 名学生、3 位导师、9 个推荐对象，覆盖全部 23 张表。人物、项目和竞赛资料均为课程演示构造，不代表真实能力评估。

示例学生 `student_lin` 的统计分析标签仍待审核，因此不计入正式能力评分。对“校园科研机会数据平台”的当前得分为 **78.86**。审核通过其等级 1 的统计分析证据后，重新推荐得到 **84.57**，同时保留原快照与旧结果。

初始数据已保存 5 个画像快照、5 个推荐批次和 45 条推荐结果。验证脚本用事务回滚，因此数据库仍保留初始演示状态。

应用演示账户为 `admin`、`student_lin`、`mentor_zhang`，统一演示密码为 `Compass2026!`。数据库保存的是 PBKDF2 密码散列；应用启动和使用见 [应用部署与使用](06-app-runbook.md)。

另一个应用场景是将统计分析重新申报为三级并通过审核：目标课题由 **78.86 → 96.00**。成长试算用相同的三级假设也得到 96.00。该场景已在隔离测试库通过，未改动本项目的初始演示数据。

## 已通过的验证

真实执行记录见 [validation.txt](../database/validation.txt)。

| 验证 | 结果 |
| --- | --- |
| 待审、驳回标签不进入画像及能力得分 | 通过 |
| 追加审核后，触发器同步状态，重新生成快照与推荐 | 通过 |
| 独立核算示例分数 78.86 → 84.57，旧快照保持不变 | 通过 |
| 指定导师的授权可见性与即时撤销 | 通过 |
| 等级范围、推荐来源互斥、外键拒绝孤立记录 | 通过 |
| EXPLAIN ANALYZE 实际使用机会筛选普通索引 | 通过 |
| pgAdmin 4 中连接项目库并查询 9 条推荐 | 通过 |

## 模型与导出文件

原生文件为 [CDM](../models/research-compass.cdm)、[LDM](../models/research-compass.ldm)、[PDM](../models/research-compass.pdm)。检查记录为 [powerdesigner-checks.json](../models/powerdesigner-checks.json)。

三个模型无检查错误。PDM 的 25 条提示及已安装资源版本的处理见 [逻辑与物理设计](04-logical-physical-design.md)。[powerdesigner-export.sql](../database/powerdesigner-export.sql) 保留原生导出结果，初始化采用上面已验证的 01—04 脚本。

模型字段、关系和约束的单一来源为 `models/conceptual-model.json`；关系模式及部署 SQL 由 `scripts/build-database-model.py` 生成。`scripts/build-powerdesigner.ps1` 和其 VBS 辅助脚本负责生成原生模型与导出。

三类角色交互页面、后端接口、推荐解释、成长试算与画像历史已实现。应用测试记录见 `tests/validation.txt` 和 `tests/browser-validation.txt`。
