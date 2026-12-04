# E-R 图文件说明

`01-cdm-full.svg` 是完整概念模型，包含 23 个实体、34 条关系。`00-cdm-core.svg` 用于讲解主线，省略辅助实体；其余四张为分域图。SVG 可放大查看，核心图另附 PNG 预览。

关系两端标明基数，编号对应 `docs/03-model-dictionary.md` 的关系表。各实体仅展示主要属性；完整属性在字典和模型 JSON 中。颜色对应业务分域，不代表不同的数据库或服务。

`01-cdm-full.mmd` 为可编辑的 Mermaid E-R 源码，使用其 [官方 E-R 语法](https://mermaid.js.org/syntax/entityRelationshipDiagram.html)。`.dot` 文件为 Graphviz 可编辑源文件。PowerDesigner 原生 CDM、LDM、PDM 已保存到 `models`，检查结果见项目运行说明。

## 重新生成

1. 编辑 `models/conceptual-model.json`。
2. 从项目根目录运行 `python -B scripts/build-diagrams.py`，生成字典、Mermaid 和 DOT。
3. 使用已有 Node.js 和 `@viz-js/viz` 运行 `node scripts/render-diagrams.mjs`。如该模块不在项目依赖中，第二个参数可传入已经安装的模块文件 URL；不需要下载新环境。

运行前将 TEMP 和 TMP 指向项目内 `.runtime/tmp`。这些命令只处理模型文件，不连接数据库，也不替代 PowerDesigner 的模型检查。
