"""End-to-end business checks on a disposable database in the project cluster."""

import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from server import app, connect
from psycopg import sql


def counts(database):
    with connect(database) as db:
        names = db.execute("SELECT tablename FROM pg_tables WHERE schemaname='compass' ORDER BY tablename").fetchall()
        return {r["tablename"]: db.execute(sql.SQL("SELECT count(*) AS n FROM compass.{}").format(sql.Identifier(r["tablename"]))).fetchone()["n"] for r in names}


class ApplicationFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.database = f"compass_test_{os.getpid()}"
        cls.original_database = app.config["DATABASE_NAME"]
        cls.main_counts = counts(cls.original_database)
        with connect("postgres") as db:
            db.autocommit = True
            db.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0 ENCODING 'UTF8'").format(sql.Identifier(cls.database)))
        app.config.update(TESTING=True, DATABASE_NAME=cls.database)

    @classmethod
    def tearDownClass(cls):
        app.config["DATABASE_NAME"] = cls.original_database
        with connect("postgres") as db:
            db.autocommit = True
            db.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(cls.database)))
        if counts(cls.original_database) != cls.main_counts:
            raise AssertionError("The main demonstration database changed during isolated tests")
        print("\nDisposable test database removed; main database table counts unchanged.")

    def setUp(self):
        with connect(self.database) as db:
            db.autocommit = True
            db.execute("DROP SCHEMA IF EXISTS compass CASCADE")
            for name in ("01-schema.sql", "02-objects.sql", "03-recommendation.sql", "04-demo-data.sql"):
                db.execute((ROOT / "database" / name).read_text(encoding="utf-8"), prepare=False)

    def client(self, name):
        client = app.test_client()
        result = client.post("/api/login", json={"login_name": name, "password": "Compass2026!"})
        self.assertEqual(result.status_code, 200, result.json)
        self.assertNotIn("password", str(result.json))
        return client

    def request(self, client, method, path, data=None, status=200):
        result = client.open("/api" + path, method=method, json=data if data is not None else ({} if method != "GET" else None))
        self.assertEqual(result.status_code, status, result.json)
        return result.json

    def target(self, result, target_id=201):
        return next(i for i in result["items"] if i["target_id"] == target_id)

    def test_01_authentication_and_roles(self):
        anonymous = app.test_client()
        self.request(anonymous, "GET", "/student/workspace", status=401)
        self.request(anonymous, "POST", "/login", {"login_name": "student_wang", "password": "wrong"}, status=401)
        for name, role in (("student_wang", "student"), ("mentor_zhang", "mentor"), ("admin", "admin")):
            client = self.client(name)
            data = self.request(client, "GET", f"/{role}/workspace")
            self.assertEqual(data["user"]["role"], role)
            if role == "student":
                self.assertEqual(data["user"]["display_name"], "王唯卓")
                for portrait in [data["portrait"], data["snapshots"][0]["snapshot_data"]]:
                    self.assertEqual((portrait["display_name"], portrait["student_no"]), ("王唯卓", "2024401038"))
            self.assertNotIn("password_hash", str(data))
            other = "admin" if role != "admin" else "student"
            self.request(client, "GET", f"/{other}/workspace", status=403)

    def test_02_evidence_review_recommendation_and_history(self):
        student, admin = self.client("student_wang"), self.client("admin")
        original = self.request(student, "GET", "/student/recommendations")
        self.assertEqual(self.target(original)["total_score"], 78.86)
        record = self.request(student, "POST", "/student/records/course", {"course_id": 3, "term": "2026秋", "grade": 95})
        submission = self.request(student, "PUT", "/student/tags/3", {"level": 3, "evidence": [{"kind": "course", "source_id": record["record_id"], "description": "完成统计分析报告，能独立选择检验方法并解释结果。"}]})
        before = self.request(student, "GET", "/student/workspace")
        self.assertNotIn(3, [t["tag_id"] for t in before["portrait"]["approved_tags"]])
        self.request(admin, "POST", f'/admin/reviews/{submission["student_tag_id"]}', {"decision": "approved", "comment": "已核对统计课程成果，支持独立分析等级。"})
        generated = self.request(student, "POST", "/student/recommendations")
        self.assertEqual(self.target(generated)["total_score"], 96)
        old = self.request(student, "GET", f'/student/recommendations?run_id={original["run"]["run_id"]}')
        self.assertEqual(self.target(old)["total_score"], 78.86)
        self.request(student, "PUT", f'/student/records/course/{record["record_id"]}', {"course_id": 3, "term": "2026秋", "grade": 0})
        updated = self.request(student, "GET", "/student/workspace")
        self.assertEqual(next(r for r in updated["records"]["course"] if r["course_record_id"] == record["record_id"])["grade"], 0)
        self.assertEqual(next(t for t in updated["tags"] if t["tag_id"] == 3)["review_status"], "pending")
        history = self.request(student, "GET", f'/student/recommendations?run_id={generated["run"]["run_id"]}')
        self.assertEqual(self.target(history)["total_score"], 96)

    def test_03_simulation_changes_no_real_data(self):
        student = self.client("student_wang")
        before = self.request(student, "GET", "/student/workspace")
        before_counts = counts(self.database)
        result = self.request(student, "POST", "/student/simulate", {"overrides": {"3": 3}})
        target = self.target(result)
        self.assertEqual((target["before_score"], target["total_score"]), (78.86, 96))
        self.assertEqual((target["before_rank"], target["after_rank"]), (2, 1))
        for level, (total, rank) in enumerate([(78.86, 2), (84.57, 2), (90.29, 2), (96, 1), (96, 1), (96, 1)]):
            trial = self.request(student, "POST", "/student/simulate",
                                 {"basis": result["basis"], "overrides": {"3": level}})
            item = self.target(trial)
            self.assertFalse(trial["updated"])
            self.assertEqual((item["total_score"], item["after_rank"]), (total, rank))
        self.assertEqual(before_counts, counts(self.database))
        self.assertEqual(before, self.request(student, "GET", "/student/workspace"))

    def test_04_scoped_privacy_and_immediate_revocation(self):
        student, zhang, du, gu = (self.client(n) for n in ("student_wang", "mentor_zhang", "mentor_du", "mentor_gu"))
        visible = self.request(zhang, "GET", "/mentor/students/1")
        self.assertEqual(set(visible["records"]), {"course"})
        self.assertTrue(all("evidence" not in t for t in visible["profile"]["approved_tags"]))
        self.request(du, "GET", "/mentor/students/1", status=404)
        partial = self.request(gu, "GET", "/mentor/students/3")
        self.assertNotIn("profile", partial)
        self.assertEqual(set(partial["records"]), {"research"})
        workspace = self.request(gu, "GET", "/mentor/workspace")
        self.assertIsNone(next(s for s in workspace["students"] if s["student_id"] == 3)["display_name"])
        self.request(student, "PUT", "/student/grants/1", {"scopes": []})
        self.request(zhang, "GET", "/mentor/students/1", status=404)
        self.assertEqual(self.request(zhang, "GET", "/mentor/workspace")["students"], [])

    def test_05_student_cannot_change_other_students_data(self):
        student, other = self.client("student_wang"), self.client("student_chen")
        before = self.request(student, "GET", "/student/workspace")
        self.request(student, "PUT", "/student/records/course/21", {"course_id": 2, "term": "2026秋", "grade": 99}, status=404)
        self.request(student, "PUT", "/student/tags/3", {"level": 3, "evidence": [{"kind": "course", "source_id": 21, "description": "引用了别人的课程"}]}, status=400)
        other_rec = self.request(other, "GET", "/student/recommendations")
        self.request(student, "GET", f'/student/recommendations?run_id={other_rec["run"]["run_id"]}', status=404)
        self.request(student, "POST", "/student/feedback", {"item_id": other_rec["items"][0]["item_id"], "action": "interested"}, status=404)
        self.assertEqual(before, self.request(student, "GET", "/student/workspace"))

    def test_06_opportunity_lifecycle_feedback_and_frozen_explanation(self):
        mentor, other, student = (self.client(n) for n in ("mentor_zhang", "mentor_du", "student_wang"))
        project = self.request(mentor, "POST", "/projects", {"project_title": "测试课题", "research_direction": "数据库", "summary": "学生参与数据分析", "status": "ongoing", "starts_on": "2026-12-01"})
        data = {"target_kind": "project", "source_id": project["project_id"], "headline": "测试课题招募", "summary": "独立测试机会", "status": "published", "requirements": [{"tag_id": 1, "required_level": 3, "importance": 5}]}
        target_id = self.request(mentor, "POST", "/targets", data)["target_id"]
        self.request(other, "PUT", f"/targets/{target_id}", data, status=403)
        generated = self.request(student, "POST", "/student/recommendations")
        item = self.target(generated, target_id)
        self.request(student, "POST", "/student/feedback", {"item_id": item["item_id"], "action": "click"})
        self.request(student, "POST", "/student/feedback", {"item_id": item["item_id"], "action": "interested", "reason": "研究方向符合兴趣"})
        own = self.request(mentor, "GET", "/mentor/workspace")
        opportunity = next(t for t in own["targets"] if t["target_id"] == target_id)
        self.assertEqual((opportunity["clicks"], opportunity["interested"]), (1, 1))
        self.request(mentor, "POST", f"/targets/{target_id}/close")
        self.request(mentor, "PUT", f"/targets/{target_id}", {**data, "headline": "改名后的课题", "status": "closed"})
        latest = self.request(student, "POST", "/student/recommendations")
        self.assertNotIn(target_id, [i["target_id"] for i in latest["items"]])
        historical = self.request(student, "GET", f'/student/recommendations?run_id={generated["run"]["run_id"]}')
        self.assertEqual(self.target(historical, target_id)["explanation_data"]["headline"], "测试课题招募")

    def test_07_accounts_and_immutable_policy_versions(self):
        admin, student = self.client("admin"), self.client("student_wang")
        old = self.request(student, "GET", "/student/recommendations")
        new = self.request(admin, "POST", "/admin/accounts", {"role": "student", "display_name": "测试学生", "login_name": "test_student", "password": "Compass2026!", "student_no": "TEST001", "major": "计算机科学", "cohort": 2026})
        fresh = self.client("test_student")
        self.assertEqual(self.request(fresh, "GET", "/student/workspace")["tags"], [])
        self.request(admin, "POST", "/admin/policies", {"version_code": "v2-test", "policy_name": "测试策略", "ability_weight": 0.6})
        generated = self.request(student, "POST", "/student/recommendations")
        self.assertEqual(generated["run"]["version_code"], "v2-test")
        self.assertEqual(self.target(generated)["explanation_data"]["ability_weight"], 0.6)
        historical = self.request(student, "GET", f'/student/recommendations?run_id={old["run"]["run_id"]}')
        self.assertEqual(self.target(historical)["explanation_data"]["ability_weight"], 0.8)
        self.assertEqual(self.target(historical)["total_score"], 78.86)
        self.request(admin, "PUT", f'/admin/accounts/{new["account_id"]}/status', {"status": "disabled"})
        self.request(fresh, "GET", "/student/workspace", status=401)

    def test_08_plan_reloads_live_requirements_and_protects_history(self):
        student, mentor = (self.client(n) for n in ("student_wang", "mentor_zhang"))
        before = self.request(student, "POST", "/student/simulate")
        current = self.target(self.request(student, "GET", "/student/recommendations"))
        project = self.target({"items": self.request(mentor, "GET", "/mentor/workspace")["targets"]})
        for row in project["requirements"]:
            if row["tag_id"] == 3:
                row["required_level"] = 5
        project.update(headline="改名后的课题", summary="升级统计要求", source_id=project["project_id"])
        self.request(mentor, "PUT", "/targets/201", project)
        refreshed = self.request(student, "POST", "/student/simulate",
                                 {"basis": before["basis"], "overrides": {"3": 3}})
        self.assertTrue(refreshed["updated"])
        self.assertEqual(refreshed["changes"], [])
        self.assertEqual(self.target(refreshed)["explanation_data"]["headline"], project["headline"])
        result = self.request(student, "POST", "/student/simulate",
                              {"basis": refreshed["basis"], "overrides": {"3": 3}})
        self.assertEqual(self.target(result)["total_score"], 89.14)
        historical = self.target(self.request(student, "GET", "/student/recommendations"))
        self.assertEqual(historical["summary"], current["summary"])
        self.assertEqual(historical["explanation_data"], current["explanation_data"])
        self.request(mentor, "PUT", "/targets/201", {**project, "deadline": "2020-01-01"})
        expired = self.request(student, "POST", "/student/simulate", {"basis": result["basis"]})
        self.assertTrue(expired["updated"])
        self.assertNotIn(201, [i["target_id"] for i in expired["items"]])
        self.assertFalse(self.target(self.request(student, "GET", "/student/recommendations"))["available"])

    def test_09_history_keeps_catalog_size_after_a_new_tag(self):
        student, admin = self.client("student_wang"), self.client("admin")
        v1 = self.request(student, "GET", "/student/workspace")["snapshots"][0]["snapshot_data"]
        self.assertEqual((v1["axis_version"], v1["catalog_size"]), (1, 12))
        self.request(admin, "POST", "/admin/tags", {"category_id": 2, "tag_code": "EXTRA",
                     "tag_name": "新增技能", "description": "测试历史分母"})
        self.request(student, "POST", "/student/recommendations")
        v2, old = self.request(student, "GET", "/student/workspace")["snapshots"]
        self.assertEqual(v2["snapshot_data"]["catalog_size"], 13)
        self.assertEqual(old["snapshot_data"], v1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
