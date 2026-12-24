# 实验验收索引

## 已完成并有运行依据

| 要求 | 交付入口 | 依据 |
| --- | --- | --- |
| 选题与需求规划 | [01-project-plan.md](01-project-plan.md) | 题库选题 12、三角色、七项功能与范围 |
| 不少于 20 个实体的 E-R 图 | [完整图](../diagrams/01-cdm-full.svg)、[核心图](../diagrams/00-cdm-core.svg) | 23 个实体、34 条关系及分域图 |
| 概念、逻辑、物理模型 | [CDM](../models/research-compass.cdm)、[LDM](../models/research-compass.ldm)、[PDM](../models/research-compass.pdm) | 原生 PowerDesigner 检查无错误；提示说明在 [物理设计](04-logical-physical-design.md) |
| 主外键、空值、唯一与业务规则 | [01-schema.sql](../database/01-schema.sql)、[字典](03-model-dictionary.md) | 23 主键、34 外键、23 唯一约束、24 CHECK；模型与实际列一致 |
| 视图 | [02-objects.sql](../database/02-objects.sql)、[03-recommendation.sql](../database/03-recommendation.sql) | 实时画像、授权摘要、历史排名三个视图 |
| 非主键/外键索引 | `idx_target_status_kind_deadline` | 实际 EXPLAIN ANALYZE 使用该索引；见 [数据库记录](../database/validation.txt) |
| 触发器 | `trg_tag_review_apply` | 管理员追加审核后同步标签状态，数据库与应用验证均通过 |
| 存储函数 | 快照、评分、生成推荐与触发器函数 | 共 4 个函数，包含真实读写与纯计算 |
| 模拟数据与三类推荐 | [04-demo-data.sql](../database/04-demo-data.sql) | 5 学生、3 导师、9 目标；初始 5 快照、5 批次、45 结果 |
| 交互前端与三角色 | [应用](../app)、[使用说明](06-app-runbook.md) | 学生提交 → 管理员审核 → 推荐变化 → 导师按范围访问 |
| 反馈、隐私与历史 | [浏览器记录](../tests/browser-validation.txt) | 浏览与态度保存，授权撤销即时生效，旧画像与评分保留 |
| 创新性 | [试算截图](../output/app/03-growth-simulation.png)、[演示讲解](07-demo-guide.md) | 解释差距；假设统计三级得 96.00，试算不写入真实数据 |
| 画像宽表可视化 | [应用](../app)、[运行说明](06-app-runbook.md) | 管理员「画像宽表」页直接读取 v_student_portrait，可打开单人画像详情 |
| 反馈与点击日志 | [应用](../app)、[运行说明](06-app-runbook.md) | 管理员「反馈日志」页展示浏览、感兴趣与不感兴趣记录及原因 |
| 打分构成 | [应用](../app) | 推荐卡片与依据弹窗展示能力与兴趣的分项贡献及权重 |
| 账户信息 | [应用](../app)、[运行说明](06-app-runbook.md) | 右上角头像进入，可改姓名、头像与个人介绍并写入数据库 |
| 部署过程 | [数据库运行](05-database-runbook.md)、[应用部署](06-app-runbook.md) | 复用已安装工具、明确初始化与启动、提供账户和复现方法 |
| 实测 | [15 项数据库测试与 9 项应用测试](../tests/validation.txt)、[页面截图](../output/app) | 隔离库验证了历史广度、条件变更、试算分数和操作流程，正式库数据保留 |
| 本地 Git 版本记录 | 项目 `.git` | 按规划、数据库、应用阶段记录提交；运行时和缓存排除 |
| 五分钟以内的实际展示视频 | [MP4](../output/答辩版/实验四-王唯卓-2024401038.mp4)、[元数据](../output/demo/recording.json) | 4 分 48 秒，1728 × 1080。已解码 7,200 帧并检查 59 个场景 |
| 远端项目分支 | [GitHub / research-compass](https://github.com/Communisttll/python-/tree/research-compass) | 课程设计使用独立分支，保留原有 main 分支 |

## 提交前尚需落实

| 项目 | 状态 |
| --- | --- |
| 课程平台最终提交 | 依课程入口提交仓库链接、模型、文档和视频 |

本项目使用 **PostgreSQL 18** 和 **pgAdmin 4**。

项目仓库位于 GitHub 的 `research-compass` 分支。

初始化数据包括 5 名学生、5 个推荐批次、45 条推荐结果、17 条反馈及 12 个标签。测试在独立数据库执行。
