# 学生画像与科研推荐系统

本项目完成数据库课程设计选题 12，以学生经历和审核后的能力标签为依据，推荐导师、课题和竞赛，并说明推荐理由与能力差距。

当前阶段：**已完成规划、原生 CDM/LDM/PDM 与数据库核心；下一阶段实现交互应用**。

## 设计入口

- [项目规划与实验要求对照](docs/01-project-plan.md)
- [E-R 设计说明](docs/02-er-design.md)
- [实体与关系字典](docs/03-model-dictionary.md)
- [完整 E-R 图](diagrams/01-cdm-full.svg)
- [核心业务 E-R 图](diagrams/00-cdm-core.svg)
- [可编辑 Mermaid 源码](diagrams/01-cdm-full.mmd)
- [结构化模型源文件](models/conceptual-model.json)
- [逻辑与物理设计](docs/04-logical-physical-design.md)
- [数据库启动与验证说明](docs/05-database-runbook.md)

## 当前可运行内容

PostgreSQL 18.6 项目库包含 23 张业务表、34 条外键、3 个视图、1 个审核触发器和 4 个业务函数。5 名学生、3 位导师、9 个推荐对象的演示数据已生成 45 条可解释推荐。核心验证和 pgAdmin 4 查询已通过。

```powershell
.\scripts\start-database.ps1
.\scripts\start-pgadmin.ps1
```

在 pgAdmin 4 展开“数据库课程设计”中的项目连接，查看 `research_compass`。连接为 `127.0.0.1:55433`，数据和 pgAdmin 桌面缓存均在项目 `.runtime` 内。初始化顺序与模型提示见运行说明。

## 实现方向

使用 PostgreSQL，应用采用单体后端加本地静态前端。画像通过普通视图聚合，历史画像单独保存快照。推荐使用可解释的加权匹配，保留每次评分的依据；技能试算使用独立的假设场景。

三个用户角色为学生、教师或导师、学业中心管理员。第一版覆盖题库的七项基本功能，特色集中在推荐理由和成长路径试算。

## 项目约定

所有源码、文档、数据库数据、日志、临时文件、依赖和构建缓存均放在本目录内。读取已经安装的程序和系统字体可以使用原路径；不向 C 盘安装或下载文件，不调整全局配置。

每个阶段先完成可检查的交付物，再进入下一阶段。只实现必要的业务规则和数据库完整性约束，避免围绕个别边界情况堆叠代码。

阶段状态和下一步见 [项目规划](docs/01-project-plan.md)。
