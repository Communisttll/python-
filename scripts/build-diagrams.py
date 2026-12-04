"""Generate editable E-R sources and the dictionary from the conceptual model."""

import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((ROOT / "models/conceptual-model.json").read_text(encoding="utf-8"))
ENTITIES = {e["code"]: e for e in MODEL["entities"]}
RELATIONS = MODEL["relationships"]
DIAGRAMS = ROOT / "diagrams"


def check_model():
    assert len(ENTITIES) == len(MODEL["entities"]) == 23, "Expected 23 distinct entities"
    relation_ids = set()
    foreign_keys = set()
    connected = set()
    for entity in ENTITIES.values():
        attrs = entity["attributes"]
        assert len({a["code"] for a in attrs}) == len(attrs), entity["code"]
        assert sum(a.get("primary", False) for a in attrs) == 1, entity["code"]
    for relation in RELATIONS:
        assert relation["id"] not in relation_ids
        relation_ids.add(relation["id"])
        assert relation["parent"] in ENTITIES and relation["child"] in ENTITIES
        fk = (relation["child"], relation["foreign_key"])
        assert fk not in foreign_keys, fk
        foreign_keys.add(fk)
        connected.update((relation["parent"], relation["child"]))
        assert relation["foreign_key"] not in {
            a["code"] for a in ENTITIES[relation["child"]]["attributes"]
        }, "Conceptual attributes must not duplicate migrated foreign keys"
    assert connected == set(ENTITIES), "An entity has no business relationship"


def quoted(text):
    return json.dumps(text, ensure_ascii=False)


def node_label(entity, compact=False):
    color = MODEL["groups"][entity["group"]]["color"]
    title = html.escape(entity["name"])
    code = html.escape(entity["code"])
    width = 190 if compact else 250
    lines = [
        f'<TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="7" WIDTH="{width}" COLOR="#cbd5e1">',
        f'<TR><TD WIDTH="{width}" BGCOLOR="{color}"><FONT COLOR="white" POINT-SIZE="14"><B>{title}</B></FONT>'
        f'<BR/><FONT COLOR="white" POINT-SIZE="10">{code}</FONT></TD></TR>',
    ]
    if not compact:
        attrs = [a for a in entity["attributes"] if a["code"] != "password_hash"][:3]
        body = []
        for attr in attrs:
            display = ("标识 " if attr.get("primary") else attr["name"] + "  ") + attr["code"]
            body.append(html.escape(display))
        lines.append(f'<TR><TD WIDTH="{width}" ALIGN="LEFT" BGCOLOR="white"><FONT POINT-SIZE="10">'
                     + '<BR ALIGN="LEFT"/>'.join(body) + '</FONT></TD></TR>')
    lines.append("</TABLE>")
    return "".join(lines)


def write_dot(filename, title, selected, compact=False, labels=False):
    subset = set(selected)
    relations = [r for r in RELATIONS if r["parent"] in subset and r["child"] in subset]
    count = f"{len(subset)} 个实体  /  {len(relations)} 条关系"
    subtitle = "概念模型：主要属性；关系编号与完整定义见模型字典"
    if compact:
        subtitle = "核心业务摘图：辅助实体省略；完整模型为 23 实体、34 关系"
    lines = [
        "digraph ER {",
        'graph [rankdir=TB, bgcolor="#f8fafc", pad="0.45", nodesep="0.38", ranksep="0.85",',
        '  splines=polyline, outputorder=edgesfirst, fontname="Microsoft YaHei", fontsize=20,',
        f'  labelloc=t, label={quoted(title + chr(10) + count + chr(10) + subtitle)}];',
        'node [shape=plain, fontname="Microsoft YaHei"];',
        'edge [fontname="Microsoft YaHei", fontsize=10, color="#94a3b8", fontcolor="#475569",',
        '  arrowhead=none, arrowsize=0.6, labeldistance=2.0, labelfontsize=10];',
    ]
    for code, entity in ENTITIES.items():
        if code in subset:
            lines.append(f'{code} [label=<{node_label(entity, compact)}>];')
    for r in relations:
        parent_card = "0..1" if r["parent_optional"] else "1"
        child_card = "0..1" if r["child_unique"] else "0..N"
        label = r["id"] + (" " + r["label"] if labels else "")
        lines.append(f'{r["parent"]} -> {r["child"]} '
                     f'[label={quoted(label)}, taillabel={quoted(parent_card)}, headlabel={quoted(child_card)}];')
    lines.append("}")
    (DIAGRAMS / f"{filename}.dot").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_mermaid():
    lines = ["erDiagram", "    direction TB"]
    for r in RELATIONS:
        left = "|o" if r["parent_optional"] else "||"
        right = "o|" if r["child_unique"] else "o{"
        lines.append(f'    {r["parent"]} {left}..{right} {r["child"]} : "{r["id"]} {r["label"]}"')
    for e in ENTITIES.values():
        lines.append(f'    {e["code"]}["{e["name"]}"] {{')
        for a in e["attributes"]:
            pk = " PK" if a.get("primary") else ""
            lines.append(f'        {a["type"]} {a["code"]}{pk} "{a["name"]}"')
        lines.append("    }")
    (DIAGRAMS / "01-cdm-full.mmd").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dictionary():
    lines = [
        "# 实体与关系字典", "",
        "概念模型包含 **23 个实体、34 条关系**。本文件由 `models/conceptual-model.json` 生成。",
        "类型为逻辑类型；外键列在 LDM 阶段迁移。文档型字段表示有意保存的历史画像或计算投影。", "",
        "## 实体总表", "",
        "| 编号 | 分域 | 实体 | 英文代码 | 业务含义 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for i, e in enumerate(ENTITIES.values(), 1):
        group = MODEL["groups"][e["group"]]["name"]
        lines.append(f'| E{i:02d} | {group} | {e["name"]} | `{e["code"]}` | {e["description"]} |')
    lines += ["", "## 关系与基数", "",
              "父端基数表示一条子记录对应的父记录数量，子端基数表示一条父记录可关联的子记录数量。", "",
              "| 编号 | 父实体 | 子实体 | 业务关系 | 父端 | 子端 | 计划迁移的外键 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in RELATIONS:
        parent = ENTITIES[r["parent"]]["name"]
        child = ENTITIES[r["child"]]["name"]
        pc = "0..1" if r["parent_optional"] else "1"
        cc = "0..1" if r["child_unique"] else "0..N"
        lines.append(f'| {r["id"]} | {parent} | {child} | {r["label"]} | {pc} | {cc} | `{r["foreign_key"]}` |')
    lines += ["", "推荐对象三条可选关系必须按对象类型恰好选择一条；证据的三条经历来源关系最多选择一条。",
              "学生角色、审核人与发布人的角色规则、证据归属等跨实体规则详见 E-R 设计说明。", "",
              "## 属性字典", ""]
    types = {"identifier": "标识符", "text": "文本", "integer": "整数", "decimal": "定点数", "code": "代码值",
             "datetime": "日期时间", "date": "日期", "boolean": "布尔值", "document": "历史文档投影"}
    for e in ENTITIES.values():
        lines += [f'### {e["name"]} {e["code"]}', "", e["description"], "",
                  "| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |",
                  "| --- | --- | --- | --- | --- |"]
        for a in e["attributes"]:
            required = "是" if a["required"] else "否"
            primary = "主标识" if a.get("primary") else ""
            lines.append(f'| `{a["code"]}` | {a["name"]} | {types[a["type"]]} | {required} | {primary} |')
        related = [r for r in RELATIONS if r["child"] == e["code"]]
        if related:
            lines += ["", "LDM 计划迁移：" + "；".join(
                f'`{r["foreign_key"]}` → `{r["parent"]}`（' +
                ("可空" if r["parent_optional"] else "必填") +
                ("，唯一" if r["child_unique"] else "") + "）" for r in related) + "。"]
        lines.append("")
    (ROOT / "docs/03-model-dictionary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    check_model()
    DIAGRAMS.mkdir(exist_ok=True)
    write_dictionary()
    write_mermaid()
    write_dot("01-cdm-full", "学生画像与科研推荐系统 E-R 全图", ENTITIES, labels=False)
    write_dot("00-cdm-core", "学生画像与科研推荐系统 核心业务 E-R", [
        "student", "course_record", "competition_record", "research_record", "student_tag", "tag_evidence",
        "tag", "recommendation_target", "target_requirement", "profile_snapshot", "recommendation_run",
        "recommendation_item"], compact=True)
    write_dot("02-cdm-experience", "E-R 分图：账户身份与经历档案", [
        "account", "student", "mentor", "course", "course_record", "competition", "competition_record",
        "research_project", "research_record"])
    write_dot("03-cdm-tags", "E-R 分图：标签、证据与审核", [
        "student", "account", "tag_category", "tag", "student_tag", "tag_evidence", "tag_review",
        "student_interest", "course_record", "competition_record", "research_record"])
    write_dot("04-cdm-recommendation", "E-R 分图：推荐目标、快照与结果", [
        "student", "mentor", "research_project", "competition", "recommendation_target", "target_requirement",
        "tag", "recommendation_policy", "profile_snapshot", "recommendation_run", "recommendation_item",
        "recommendation_feedback"])
    write_dot("05-cdm-privacy", "E-R 分图：学生向导师授权资料范围", [
        "account", "student", "mentor", "privacy_grant"])
    print(f"Model check: {len(ENTITIES)} entities, {len(RELATIONS)} relationships; all endpoints valid, no isolated entity.")
    print("Wrote 6 DOT sources, Mermaid source, and the entity/relationship dictionary.")
