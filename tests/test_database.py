"""逐项验证数据库对象与业务规则。

在项目集群内创建一次性数据库，从 01—04 脚本重建后测试，结束时删除，
并确认正式演示库的表行数未变。覆盖：对象清单、24 条 CHECK、唯一约束、
外键、3 个视图、审核触发器、4 个函数、索引使用与历史不可变性。
"""

import os
import sys
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from server import app, connect  # noqa: E402  # 先导入以注册 libpq 的 DLL 目录
import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402
from psycopg.types.json import Jsonb  # noqa: E402

SCHEMA_FILES = ("01-schema.sql", "02-objects.sql", "03-recommendation.sql", "04-demo-data.sql")
CHECK_VIOLATION = "23514"
UNIQUE_VIOLATION = "23505"
FOREIGN_KEY_VIOLATION = "23503"
INVALID_PARAMETER = "22023"
NOT_NULL_VIOLATION = "23502"


def table_counts(database):
    with connect(database) as db:
        names = db.execute("SELECT tablename FROM pg_tables WHERE schemaname='compass' ORDER BY tablename").fetchall()
        return {
            row["tablename"]: db.execute(
                sql.SQL("SELECT count(*) AS n FROM compass.{}").format(sql.Identifier(row["tablename"]))
            ).fetchone()["n"]
            for row in names
        }


def round2(value):
    """按 PostgreSQL numeric round 的规则（四舍五入、远离零）保留两位小数。"""
    scaled = Fraction(value) * 100
    whole = scaled.numerator // scaled.denominator
    if scaled - whole >= Fraction(1, 2):
        whole += 1
    return Decimal(whole) / Decimal(100)


class DatabaseObjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.database = f"compass_dbtest_{os.getpid()}"
        cls.main_database = app.config["DATABASE_NAME"]
        cls.main_counts = table_counts(cls.main_database)
        with connect("postgres") as db:
            db.autocommit = True
            db.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0 ENCODING 'UTF8'").format(sql.Identifier(cls.database)))

    @classmethod
    def tearDownClass(cls):
        with connect("postgres") as db:
            db.autocommit = True
            db.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(cls.database)))
        if table_counts(cls.main_database) != cls.main_counts:
            raise AssertionError("正式演示库的表行数在测试期间发生变化")
        print("\n一次性测试数据库已删除；正式演示库表行数未变。")

    def setUp(self):
        with connect(self.database) as db:
            db.autocommit = True
            db.execute("DROP SCHEMA IF EXISTS compass CASCADE")
            for name in SCHEMA_FILES:
                db.execute((ROOT / "database" / name).read_text(encoding="utf-8"), prepare=False)

    # ---------- 辅助 ----------
    def query(self, statement, params=()):
        """执行语句；写语句没有结果集时返回空列表。"""
        with connect(self.database) as db:
            cursor = db.execute(statement, params)
            return cursor.fetchall() if cursor.description else []

    def one(self, statement, params=()):
        return self.query(statement, params)[0]

    def expect_failure(self, statement, params=(), sqlstate=None, constraint=None):
        db = connect(self.database)
        try:
            db.execute(statement, params)
        except psycopg.Error as error:
            if sqlstate and error.sqlstate != sqlstate:
                raise AssertionError(f"期望 {sqlstate}，实际 {error.sqlstate}：{error}") from error
            if constraint and error.diag.constraint_name != constraint:
                raise AssertionError(f"期望约束 {constraint}，实际 {error.diag.constraint_name}：{error}") from error
            return error
        finally:
            db.rollback()
            db.close()
        raise AssertionError("语句本应失败却成功：" + statement)

    def new_account(self, login_name, role):
        return self.one(
            "INSERT INTO account(login_name,password_hash,display_name,role) VALUES (%s,'x',%s,%s) RETURNING account_id",
            (login_name, login_name, role),
        )["account_id"]

    def new_mentor(self, suffix):
        account_id = self.new_account(f"mentor_{suffix}", "mentor")
        return self.one(
            "INSERT INTO mentor(staff_no,department,title,bio,account_id) VALUES (%s,'测试学院','讲师','测试导师',%s) RETURNING mentor_id",
            (f"M{suffix}", account_id),
        )["mentor_id"]

    def new_project(self, suffix):
        return self.one(
            "INSERT INTO research_project(project_title,research_direction,summary,status,starts_on) "
            "VALUES (%s,'测试方向','测试课题','ongoing','2026-01-01') RETURNING project_id",
            (f"测试课题{suffix}",),
        )["project_id"]

    def new_competition(self, suffix):
        return self.one(
            "INSERT INTO competition(competition_name,competition_level,season,organizer) VALUES (%s,'校级','2026','测试') RETURNING competition_id",
            (f"测试竞赛{suffix}",),
        )["competition_id"]

    def new_target(self, kind, source_id, status="published", deadline=None, requirement=True, headline="测试机会"):
        column = {"mentor": "mentor_id", "project": "project_id", "competition": "competition_id"}[kind]
        publisher = self.one("SELECT account_id FROM account WHERE role='admin' ORDER BY account_id LIMIT 1")["account_id"]
        target_id = self.one(
            sql.SQL("INSERT INTO recommendation_target(target_kind,headline,summary,status,deadline,{},publisher_id) "
                    "VALUES (%s,%s,'测试机会说明',%s,%s,%s,%s) RETURNING target_id").format(sql.Identifier(column)),
            (kind, headline, status, deadline, source_id, publisher),
        )["target_id"]
        if requirement:
            self.query("INSERT INTO target_requirement(target_id,tag_id,required_level,importance) VALUES (%s,1,3,5)", (target_id,))
        return target_id

    def latest_snapshot(self, student_id=1):
        return self.one(
            "SELECT snapshot_id,version_no,snapshot_data FROM profile_snapshot WHERE student_id=%s ORDER BY version_no DESC LIMIT 1",
            (student_id,),
        )

    def expected_scores(self, student_id, policy_id):
        """按项目文档的公式独立重算，不调用数据库函数。"""
        with connect(self.database) as db:
            policy = db.execute("SELECT ability_weight,interest_weight FROM recommendation_policy WHERE policy_id=%s", (policy_id,)).fetchone()
            levels = {r["tag_id"]: r["level"] for r in db.execute(
                "SELECT tag_id,level FROM student_tag WHERE student_id=%s AND review_status='approved'", (student_id,))}
            priorities = {r["tag_id"]: r["priority"] for r in db.execute(
                "SELECT tag_id,priority FROM student_interest WHERE student_id=%s", (student_id,))}
            requirements = db.execute(
                "SELECT rt.target_id,tr.tag_id,tr.required_level,tr.importance FROM recommendation_target rt "
                "JOIN target_requirement tr USING (target_id) "
                "WHERE rt.status='published' AND (rt.deadline IS NULL OR rt.deadline > CURRENT_TIMESTAMP) "
                "ORDER BY rt.target_id,tr.tag_id").fetchall()
        grouped = {}
        for row in requirements:
            grouped.setdefault(row["target_id"], []).append(row)
        expected = {}
        for target_id, rows in grouped.items():
            weight = sum(Fraction(r["importance"]) for r in rows)
            ability = round2(100 * sum(
                Fraction(r["importance"]) * min(Fraction(levels.get(r["tag_id"], 0), r["required_level"]), 1) for r in rows) / weight)
            interest = round2(100 * sum(
                Fraction(r["importance"]) * Fraction(priorities.get(r["tag_id"], 0), 5) for r in rows) / weight)
            total = round2(Fraction(ability) * Fraction(policy["ability_weight"]) + Fraction(interest) * Fraction(policy["interest_weight"]))
            expected[target_id] = (ability, interest, total)
        return expected

    # ---------- 1. 对象清单 ----------
    def test_01_object_inventory(self):
        tables = self.query("SELECT table_name FROM information_schema.tables WHERE table_schema='compass' AND table_type='BASE TABLE'")
        views = self.query("SELECT table_name FROM information_schema.tables WHERE table_schema='compass' AND table_type='VIEW'")
        self.assertEqual(len(tables), 23, "业务表应为 23 张")
        self.assertEqual({r["table_name"] for r in views},
                         {"v_student_portrait", "v_ranked_recommendations", "v_authorized_student_profile"})
        constraints = self.one(
            "SELECT count(*) FILTER (WHERE contype='p') AS pk, count(*) FILTER (WHERE contype='f') AS fk, "
            "count(*) FILTER (WHERE contype='u') AS uq, count(*) FILTER (WHERE contype='c') AS ck "
            "FROM pg_constraint WHERE connamespace='compass'::regnamespace")
        self.assertEqual((constraints["pk"], constraints["fk"], constraints["uq"], constraints["ck"]), (23, 34, 23, 24))
        functions = [r["proname"] for r in self.query(
            "SELECT p.proname FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace WHERE n.nspname='compass' ORDER BY p.proname")]
        self.assertEqual(functions, ["fn_apply_tag_review", "fn_create_profile_snapshot",
                                     "fn_generate_recommendations", "fn_score_profile"])
        triggers = [r["tgname"] for r in self.query(
            "SELECT tgname FROM pg_trigger WHERE tgrelid='compass.tag_review'::regclass AND NOT tgisinternal")]
        self.assertEqual(triggers, ["trg_tag_review_apply"])
        indexes = {r["indexname"] for r in self.query(
            "SELECT indexname FROM pg_indexes WHERE schemaname='compass' AND indexname IN "
            "('idx_target_status_kind_deadline','uq_one_active_policy')")}
        self.assertEqual(indexes, {"idx_target_status_kind_deadline", "uq_one_active_policy"})

    # ---------- 2. 全部 24 条 CHECK 约束 ----------
    def test_02_check_constraints(self):
        cases = [
            ("ck_account_1", "INSERT INTO account(login_name,password_hash,display_name,role) VALUES ('t_role','x','T','teacher')"),
            ("ck_account_2", "INSERT INTO account(login_name,password_hash,display_name,role,status) VALUES ('t_status','x','T','student','paused')"),
            ("ck_course_1", "INSERT INTO course(course_code,course_name,credits) VALUES ('T-CRED','测试课',0)"),
            ("ck_course_record_1", "INSERT INTO course_record(term,grade,student_id,course_id) VALUES ('2099春',101,1,1)"),
            ("ck_research_project_1", "INSERT INTO research_project(project_title,research_direction,summary,status,starts_on) VALUES ('T1','d','s','archived','2026-01-01')"),
            ("ck_research_project_2", "INSERT INTO research_project(project_title,research_direction,summary,status,starts_on,ends_on) VALUES ('T2','d','s','ongoing','2026-06-01','2026-01-01')"),
            ("ck_research_record_1", "UPDATE research_record SET left_on=joined_on - interval '1 day' WHERE research_record_id=(SELECT min(research_record_id) FROM research_record)"),
            ("ck_tag_category_1", "INSERT INTO tag_category(category_code,category_name,description) VALUES ('other','其他','x')"),
            ("ck_student_tag_1", "UPDATE student_tag SET level=6 WHERE student_tag_id=103"),
            ("ck_student_tag_2", "UPDATE student_tag SET review_status='unknown' WHERE student_tag_id=103"),
            ("ck_tag_evidence_1", "INSERT INTO tag_evidence(evidence_kind,description,student_tag_id) VALUES ('course','缺来源',103)"),
            ("ck_tag_review_1", "INSERT INTO tag_review(decision,comment,student_tag_id,reviewer_id) VALUES ('maybe','x',103,1)"),
            ("ck_student_interest_1", "UPDATE student_interest SET priority=6 WHERE student_id=1 AND tag_id=1"),
            ("ck_recommendation_target_1", "UPDATE recommendation_target SET status='archived' WHERE target_id=101"),
            ("ck_recommendation_target_2", "UPDATE recommendation_target SET project_id=1 WHERE target_id=101"),
            ("ck_target_requirement_1", "UPDATE target_requirement SET required_level=6 WHERE target_id=101 AND tag_id=1"),
            ("ck_target_requirement_2", "UPDATE target_requirement SET importance=6 WHERE target_id=101 AND tag_id=1"),
            ("ck_recommendation_policy_1", "INSERT INTO recommendation_policy(version_code,policy_name,ability_weight,interest_weight) VALUES ('v-bad','权重和不为 1',0.7,0.2)"),
            ("ck_profile_snapshot_1", "UPDATE profile_snapshot SET version_no=0 WHERE snapshot_id=(SELECT min(snapshot_id) FROM profile_snapshot)"),
            ("ck_recommendation_item_1", "UPDATE recommendation_item SET total_score=101 WHERE item_id=(SELECT min(item_id) FROM recommendation_item)"),
            ("ck_recommendation_feedback_1", "INSERT INTO recommendation_feedback(action,item_id) VALUES ('love',(SELECT min(item_id) FROM recommendation_item))"),
            ("ck_privacy_grant_1", "INSERT INTO privacy_grant(scope,student_id,mentor_id) VALUES ('all',1,2)"),
            ("ck_privacy_grant_2", "INSERT INTO privacy_grant(scope,student_id,mentor_id,granted_at,expires_at) VALUES ('profile',1,2,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP - interval '1 day')"),
            ("ck_privacy_grant_3", "UPDATE privacy_grant SET revoked_at=granted_at - interval '1 day' WHERE grant_id=(SELECT min(grant_id) FROM privacy_grant)"),
        ]
        self.assertEqual(len(cases), 24, "应覆盖全部 24 条 CHECK 约束")
        for name, statement in cases:
            with self.subTest(constraint=name):
                self.expect_failure(statement, sqlstate=CHECK_VIOLATION, constraint=name)

    # ---------- 3. 唯一约束 ----------
    def test_03_unique_constraints(self):
        cases = [
            ("uq_account_1", "INSERT INTO account(login_name,password_hash,display_name,role) VALUES ('admin','x','重复登录名','admin')"),
            ("uq_course_1", "INSERT INTO course(course_code,course_name,credits) SELECT course_code,'重复课程',1 FROM course ORDER BY course_id LIMIT 1"),
            ("uq_student_2", "INSERT INTO student(student_no,major,cohort,account_id) VALUES ('DEMO2024001','重复学号',2024,1)"),
            ("uq_student_tag_1", "INSERT INTO student_tag(level,student_id,tag_id) VALUES (3,1,1)"),
            ("uq_target_requirement_1", "INSERT INTO target_requirement(required_level,importance,target_id,tag_id) VALUES (3,3,101,1)"),
            ("uq_recommendation_item_1", "INSERT INTO recommendation_item(ability_score,interest_score,total_score,explanation_data,run_id,target_id) SELECT 1,1,1,'{}'::jsonb,run_id,target_id FROM recommendation_item ORDER BY item_id LIMIT 1"),
            ("uq_profile_snapshot_1", "INSERT INTO profile_snapshot(version_no,snapshot_data,student_id) SELECT version_no,'{}'::jsonb,student_id FROM profile_snapshot ORDER BY snapshot_id LIMIT 1"),
            ("uq_privacy_grant_1", "INSERT INTO privacy_grant(scope,student_id,mentor_id) VALUES ('profile',1,1)"),
            ("uq_recommendation_policy_1", "INSERT INTO recommendation_policy(version_code,policy_name,ability_weight,interest_weight) VALUES ('2026.12-v1','重复版本',0.8,0.2)"),
            ("uq_one_active_policy", "INSERT INTO recommendation_policy(version_code,policy_name,ability_weight,interest_weight,is_active) VALUES ('v2-active','第二个启用策略',0.8,0.2,true)"),
        ]
        for name, statement in cases:
            with self.subTest(constraint=name):
                self.expect_failure(statement, sqlstate=UNIQUE_VIOLATION, constraint=name)

    # ---------- 4. 外键 ----------
    def test_04_foreign_keys(self):
        cases = [
            ("fk_r24", "INSERT INTO target_requirement(required_level,importance,target_id,tag_id) VALUES (3,1,201,999999999)"),
            ("fk_r03", "INSERT INTO course_record(term,grade,student_id,course_id) VALUES ('2099夏',80,999999,1)"),
            ("fk_r13", "INSERT INTO tag_evidence(evidence_kind,description,student_tag_id) VALUES ('self','孤儿证据',999999)"),
            ("fk_r18", "INSERT INTO tag_review(decision,comment,student_tag_id,reviewer_id) VALUES ('approved','x',103,999999)"),
            ("fk_r30", "INSERT INTO recommendation_item(ability_score,interest_score,total_score,explanation_data,run_id,target_id) VALUES (1,1,1,'{}'::jsonb,999999,101)"),
            ("fk_r34", "INSERT INTO privacy_grant(scope,student_id,mentor_id) VALUES ('profile',1,999999)"),
        ]
        for name, statement in cases:
            with self.subTest(constraint=name):
                self.expect_failure(statement, sqlstate=FOREIGN_KEY_VIOLATION, constraint=name)
        # 被引用的父行不能删除
        self.expect_failure("DELETE FROM tag WHERE tag_id=1", sqlstate=FOREIGN_KEY_VIOLATION)
        self.expect_failure("DELETE FROM account WHERE account_id=11", sqlstate=FOREIGN_KEY_VIOLATION)
        self.expect_failure("DELETE FROM recommendation_run WHERE run_id=(SELECT min(run_id) FROM recommendation_run)",
                            sqlstate=FOREIGN_KEY_VIOLATION)

    # ---------- 5. 视图：实时画像 ----------
    def test_05_view_student_portrait(self):
        portraits = self.query("SELECT * FROM v_student_portrait ORDER BY student_id")
        self.assertEqual(len(portraits), 5)
        for row in portraits:
            student_id = row["student_id"]
            with self.subTest(student=student_id):
                for column, table in (("course_count", "course_record"), ("competition_count", "competition_record"),
                                      ("research_count", "research_record")):
                    actual = self.one(f"SELECT count(*) AS n FROM {table} WHERE student_id=%s", (student_id,))["n"]
                    self.assertEqual(row[column], actual, f"{column} 与基础表不一致")
                approved = {tag["tag_id"]: tag for tag in row["approved_tags"]}
                expected = {r["tag_id"]: r["level"] for r in self.query(
                    "SELECT tag_id,level FROM student_tag WHERE student_id=%s AND review_status='approved'", (student_id,))}
                self.assertEqual({k: v["level"] for k, v in approved.items()}, expected, "已审核能力与基础表不一致")
                pending = {r["tag_id"] for r in self.query(
                    "SELECT tag_id FROM student_tag WHERE student_id=%s AND review_status<>'approved'", (student_id,))}
                self.assertFalse(set(approved) & pending, "未通过审核的能力不应出现在画像中")
                for tag_id, tag in approved.items():
                    evidence = self.query(
                        "SELECT evidence_id FROM tag_evidence WHERE student_tag_id=(SELECT student_tag_id FROM student_tag "
                        "WHERE student_id=%s AND tag_id=%s) ORDER BY evidence_id", (student_id, tag_id))
                    self.assertEqual([e["evidence_id"] for e in tag["evidence"]], [e["evidence_id"] for e in evidence])
                interests = {tag["tag_id"]: tag["priority"] for tag in row["interests"]}
                self.assertEqual(interests, {r["tag_id"]: r["priority"] for r in self.query(
                    "SELECT tag_id,priority FROM student_interest WHERE student_id=%s", (student_id,))})

    # ---------- 6. 视图：稳定排名 ----------
    def test_06_view_ranked_recommendations(self):
        runs = self.query("SELECT DISTINCT run_id FROM v_ranked_recommendations ORDER BY run_id")
        self.assertEqual(len(runs), 5, "演示数据应为 5 个学生各生成一批推荐")
        for run in runs:
            items = self.query(
                "SELECT rank_no,total_score,target_id,ability_score,interest_score FROM v_ranked_recommendations "
                "WHERE run_id=%s ORDER BY rank_no", (run["run_id"],))
            with self.subTest(run=run["run_id"]):
                self.assertEqual([i["rank_no"] for i in items], list(range(1, len(items) + 1)), "名次应连续")
                scores = [i["total_score"] for i in items]
                self.assertEqual(scores, sorted(scores, reverse=True), "应按总分降序")
                for upper, lower in zip(items, items[1:]):
                    if upper["total_score"] == lower["total_score"]:
                        self.assertLess(upper["target_id"], lower["target_id"], "同分应按目标编号升序")
                for item in items:
                    self.assertGreaterEqual(item["ability_score"], 0)
                    self.assertLessEqual(item["total_score"], 100)

    # ---------- 7. 视图：授权画像 ----------
    def test_07_view_authorized_profile(self):
        visible = self.query("SELECT mentor_id,student_id FROM v_authorized_student_profile ORDER BY mentor_id,student_id")
        self.assertEqual([(r["mentor_id"], r["student_id"]) for r in visible], [(1, 1), (2, 2)])
        # 撤销后立即失效
        self.query("UPDATE privacy_grant SET revoked_at=CURRENT_TIMESTAMP WHERE student_id=1 AND mentor_id=1 AND scope='profile'")
        self.assertEqual(self.query("SELECT 1 FROM v_authorized_student_profile WHERE mentor_id=1"), [])
        # 同一授权行改回「已过期」后同样不出现（唯一约束不允许重复插入同键行）
        self.query("UPDATE privacy_grant SET revoked_at=NULL, granted_at=CURRENT_TIMESTAMP - interval '2 days', "
                   "expires_at=CURRENT_TIMESTAMP - interval '1 day' WHERE student_id=1 AND mentor_id=1 AND scope='profile'")
        self.assertEqual(self.query("SELECT 1 FROM v_authorized_student_profile WHERE mentor_id=1 AND student_id=1"), [])
        # 取消到期时间后重新出现
        self.query("UPDATE privacy_grant SET expires_at=NULL WHERE student_id=1 AND mentor_id=1 AND scope='profile'")
        self.assertEqual(len(self.query("SELECT 1 FROM v_authorized_student_profile WHERE mentor_id=1 AND student_id=1")), 1)
        # 仅开放经历范围时，不出现在画像摘要视图
        other_mentor = self.new_mentor("910")
        self.query("INSERT INTO privacy_grant(scope,student_id,mentor_id) VALUES ('research',1,%s)", (other_mentor,))
        self.assertEqual(self.query("SELECT 1 FROM v_authorized_student_profile WHERE mentor_id=%s", (other_mentor,)), [])
        # 未授权的导师看不到
        self.assertEqual(self.query("SELECT 1 FROM v_authorized_student_profile WHERE mentor_id=3 AND student_id=1"), [])

    # ---------- 8. 审核触发器 ----------
    def test_08_trigger_review_apply(self):
        pending = self.one("SELECT student_tag_id,tag_id FROM student_tag WHERE student_id=1 AND review_status='pending' ORDER BY student_tag_id LIMIT 1")
        tag_id = pending["tag_id"]
        status = lambda: self.one("SELECT review_status FROM student_tag WHERE student_tag_id=%s", (pending["student_tag_id"],))["review_status"]
        in_portrait = lambda: bool(self.one(
            "SELECT count(*) AS n FROM v_student_portrait p, jsonb_array_elements(p.approved_tags) a "
            "WHERE p.student_id=1 AND (a->>'tag_id')::bigint=%s", (tag_id,))["n"])

        self.assertEqual(status(), "pending")
        self.assertFalse(in_portrait(), "待审核能力不应进入画像")
        self.query("INSERT INTO tag_review(decision,comment,student_tag_id,reviewer_id) VALUES ('approved','通过',%s,1)",
                   (pending["student_tag_id"],))
        self.assertEqual(status(), "approved")
        self.assertTrue(in_portrait(), "审核通过后应进入画像")

        self.query("INSERT INTO tag_review(decision,comment,student_tag_id,reviewer_id) VALUES ('rejected','驳回',%s,1)",
                   (pending["student_tag_id"],))
        self.assertEqual(status(), "rejected", "最新一次审核结论应生效")
        self.assertFalse(in_portrait(), "驳回后应退出画像")

        self.query("INSERT INTO tag_review(decision,comment,student_tag_id,reviewer_id) VALUES ('approved','复核通过',%s,1)",
                   (pending["student_tag_id"],))
        self.assertEqual(status(), "approved")
        self.assertEqual(self.one("SELECT count(*) AS n FROM tag_review WHERE student_tag_id=%s", (pending["student_tag_id"],))["n"], 3,
                         "审核历史只追加")

        # 触发器只在 INSERT 时触发：修改历史记录不会改变当前状态
        self.query("UPDATE tag_review SET decision='rejected' WHERE student_tag_id=%s AND decision='approved'", (pending["student_tag_id"],))
        self.assertEqual(status(), "approved", "修改历史审核记录不应改变标签当前状态")

    # ---------- 9. 函数：画像快照 ----------
    def test_09_function_snapshot(self):
        before = self.latest_snapshot()
        old_data = before["snapshot_data"]
        first = self.one("SELECT fn_create_profile_snapshot(1) AS id")["id"]
        second = self.one("SELECT fn_create_profile_snapshot(1) AS id")["id"]
        versions = [r["version_no"] for r in self.query(
            "SELECT version_no FROM profile_snapshot WHERE student_id=1 ORDER BY version_no")]
        self.assertEqual(versions, [before["version_no"], before["version_no"] + 1, before["version_no"] + 2])
        snapshot = self.one("SELECT * FROM profile_snapshot WHERE snapshot_id=%s", (second,))
        self.assertEqual(snapshot["student_id"], 1)
        for key, table in (("courses", "course_record"), ("competitions", "competition_record"), ("research", "research_record")):
            self.assertEqual(len(snapshot["snapshot_data"][key]),
                             self.one(f"SELECT count(*) AS n FROM {table} WHERE student_id=1")["n"], f"{key} 数量不一致")
        self.assertEqual({t["tag_id"] for t in snapshot["snapshot_data"]["approved_tags"]},
                         {r["tag_id"] for r in self.query("SELECT tag_id FROM student_tag WHERE student_id=1 AND review_status='approved'")})
        # 历史快照不随新数据变化
        self.query("INSERT INTO course_record(term,grade,student_id,course_id) VALUES ('2026冬',88,1,2)")
        self.assertEqual(self.one("SELECT snapshot_data FROM profile_snapshot WHERE snapshot_id=%s", (before["snapshot_id"],))["snapshot_data"],
                         old_data, "历史快照被改写")
        self.assertEqual(first + 1, second)
        self.expect_failure("SELECT fn_create_profile_snapshot(999999)", sqlstate=INVALID_PARAMETER)

    # ---------- 10. 函数：评分公式 ----------
    def test_10_function_score_profile_matches_formula(self):
        snapshot = self.latest_snapshot()
        policy_id = self.one("SELECT policy_id FROM recommendation_policy WHERE is_active")["policy_id"]
        before_counts = table_counts(self.database)
        scored = self.query("SELECT * FROM fn_score_profile(%s,%s) ORDER BY target_id", (Jsonb(snapshot["snapshot_data"]), policy_id))
        self.assertEqual(table_counts(self.database), before_counts, "评分函数不应修改数据")
        expected = self.expected_scores(1, policy_id)
        self.assertEqual({r["target_id"] for r in scored}, set(expected), "参与评分的目标集合不一致")
        for row in scored:
            with self.subTest(target=row["target_id"]):
                ability, interest, total = expected[row["target_id"]]
                self.assertEqual((row["ability_score"], row["interest_score"], row["total_score"]), (ability, interest, total))
                self.assertEqual(row["explanation_data"]["policy_version"], "2026.12-v1")
                self.assertEqual(Decimal(str(row["explanation_data"]["ability_weight"])), Decimal("0.80"))
                for requirement in row["explanation_data"]["requirements"]:
                    self.assertEqual(requirement["gap"], max(requirement["required_level"] - requirement["student_level"], 0))
                    self.assertGreaterEqual(requirement["student_level"], 0)

    # ---------- 11. 函数：生成正式推荐 ----------
    def test_11_function_generate_recommendations(self):
        old_run = self.one("SELECT max(run_id) AS run_id FROM recommendation_run")["run_id"]
        old_items = self.query("SELECT item_id,target_id,total_score FROM recommendation_item WHERE run_id=%s ORDER BY item_id", (old_run,))
        old_snapshot = self.latest_snapshot()
        policy_id = self.one("SELECT policy_id FROM recommendation_policy WHERE is_active")["policy_id"]

        run_id = self.one("SELECT fn_generate_recommendations(1) AS run_id")["run_id"]
        run = self.one("SELECT * FROM recommendation_run WHERE run_id=%s", (run_id,))
        self.assertEqual(run["policy_id"], policy_id, "默认应使用启用中的策略")
        snapshot = self.one("SELECT * FROM profile_snapshot WHERE snapshot_id=%s", (run["snapshot_id"],))
        self.assertEqual(snapshot["version_no"], old_snapshot["version_no"] + 1, "每次推荐都应保存新的画像版本")
        items = self.query("SELECT target_id,ability_score,interest_score,total_score FROM recommendation_item WHERE run_id=%s ORDER BY target_id", (run_id,))
        scored = self.query("SELECT target_id,ability_score,interest_score,total_score FROM fn_score_profile(%s,%s) ORDER BY target_id",
                            (Jsonb(snapshot["snapshot_data"]), policy_id))
        self.assertEqual([tuple(r.values()) for r in items], [tuple(r.values()) for r in scored],
                         "保存的推荐结果应与评分函数一致")
        expected = self.expected_scores(1, policy_id)
        for row in items:
            self.assertEqual((row["ability_score"], row["interest_score"], row["total_score"]), expected[row["target_id"]])

        # 旧批次与旧画像保持不变
        self.assertEqual(self.query("SELECT item_id,target_id,total_score FROM recommendation_item WHERE run_id=%s ORDER BY item_id", (old_run,)),
                         old_items, "历史推荐被改写")
        self.assertEqual(self.one("SELECT snapshot_data FROM profile_snapshot WHERE snapshot_id=%s", (old_snapshot["snapshot_id"],))["snapshot_data"],
                         old_snapshot["snapshot_data"], "历史画像被改写")

        # 指定未启用的策略版本
        inactive = self.one("INSERT INTO recommendation_policy(version_code,policy_name,ability_weight,interest_weight,is_active) "
                            "VALUES ('v-test','测试策略',0.6,0.4,false) RETURNING policy_id")["policy_id"]
        explicit = self.one("SELECT fn_generate_recommendations(1,%s) AS run_id", (inactive,))["run_id"]
        item = self.one("SELECT total_score,explanation_data FROM recommendation_item WHERE run_id=%s AND target_id=201", (explicit,))
        self.assertEqual(Decimal(str(item["explanation_data"]["ability_weight"])), Decimal("0.60"))
        self.assertEqual(item["explanation_data"]["policy_version"], "v-test")
        self.expect_failure("SELECT fn_generate_recommendations(999999)", sqlstate=INVALID_PARAMETER)

    # ---------- 12. 评分范围规则 ----------
    def test_12_scoring_scope_rules(self):
        mentor_id = self.new_mentor("901")
        included = self.new_target("mentor", mentor_id, requirement=True, headline="应参与评分")
        no_requirement = self.new_target("mentor", self.new_mentor("902"), requirement=False, headline="无要求不参与")
        past = self.new_target("mentor", self.new_mentor("903"), deadline="2020-01-01 00:00:00+08", headline="已过截止")
        future = self.new_target("mentor", self.new_mentor("904"), deadline="2099-01-01 00:00:00+08", headline="未过截止")
        draft = self.new_target("mentor", self.new_mentor("905"), status="draft", headline="草稿不参与")
        closed = self.new_target("mentor", self.new_mentor("906"), status="closed", headline="已关闭不参与")
        project_target = self.new_target("project", self.new_project("901"), headline="课题机会")
        competition_target = self.new_target("competition", self.new_competition("901"), headline="竞赛机会")

        snapshot = self.latest_snapshot()
        policy_id = self.one("SELECT policy_id FROM recommendation_policy WHERE is_active")["policy_id"]
        scored = {r["target_id"] for r in self.query("SELECT target_id FROM fn_score_profile(%s,%s)", (Jsonb(snapshot["snapshot_data"]), policy_id))}
        self.assertIn(included, scored)
        self.assertIn(future, scored)
        self.assertIn(project_target, scored)
        self.assertIn(competition_target, scored)
        self.assertNotIn(no_requirement, scored, "没有标签要求的机会不应参与评分")
        self.assertNotIn(past, scored, "已过截止时间的机会不应参与评分")
        self.assertNotIn(draft, scored, "草稿不应参与评分")
        self.assertNotIn(closed, scored, "已关闭的机会不应参与评分")

        # 未审核能力按 0 计分，并在解释中给出差距
        pending = self.one("SELECT tag_id FROM student_tag WHERE student_id=1 AND review_status='pending' ORDER BY student_tag_id LIMIT 1")
        row = self.one("SELECT explanation_data FROM fn_score_profile(%s,%s) WHERE target_id=201", (Jsonb(snapshot["snapshot_data"]), policy_id))
        requirement = next(r for r in row["explanation_data"]["requirements"] if r["tag_id"] == pending["tag_id"])
        self.assertEqual(requirement["student_level"], 0, "未审核能力应按 0 计分")
        self.assertEqual(requirement["evidence"], [], "未审核能力不应带证据")

    # ---------- 13. 索引 ----------
    def test_13_index_used_by_opportunity_query(self):
        statement = ("EXPLAIN (ANALYZE,FORMAT TEXT) SELECT target_id,headline FROM recommendation_target "
                     "WHERE status='published' AND target_kind='project' "
                     "AND (deadline IS NULL OR deadline > CURRENT_TIMESTAMP) ORDER BY deadline NULLS LAST LIMIT 10")
        plan = "\n".join(r["QUERY PLAN"] for r in self.query(statement))
        self.assertIn("idx_target_status_kind_deadline", plan, "机会检索应使用该索引")
        # 关闭顺序扫描后仍然可用，证明索引与谓词匹配
        with connect(self.database) as db:
            db.execute("SET LOCAL enable_seqscan=off")
            forced = "\n".join(r["QUERY PLAN"] for r in db.execute(statement).fetchall())
        self.assertIn("idx_target_status_kind_deadline", forced)

    # ---------- 14. 历史不可变 ----------
    def test_14_history_is_immutable(self):
        old_run = self.one("SELECT max(run_id) AS run_id FROM recommendation_run WHERE snapshot_id IN "
                           "(SELECT snapshot_id FROM profile_snapshot WHERE student_id=1)")["run_id"]
        old_items = self.query("SELECT item_id,target_id,ability_score,interest_score,total_score,explanation_data "
                               "FROM recommendation_item WHERE run_id=%s ORDER BY item_id", (old_run,))
        old_snapshot = self.one("SELECT snapshot_id,snapshot_data FROM profile_snapshot WHERE snapshot_id="
                                "(SELECT snapshot_id FROM recommendation_run WHERE run_id=%s)", (old_run,))
        old_score = next(i["total_score"] for i in old_items if i["target_id"] == 201)

        self.query("UPDATE student_tag SET level=3 WHERE student_tag_id=103")
        self.query("INSERT INTO tag_review(decision,comment,student_tag_id,reviewer_id) VALUES ('approved','补齐统计能力',103,1)")
        self.query("UPDATE course_record SET grade=grade - 5 WHERE student_id=1")
        new_run = self.one("SELECT fn_generate_recommendations(1) AS run_id")["run_id"]
        new_score = self.one("SELECT total_score FROM recommendation_item WHERE run_id=%s AND target_id=201", (new_run,))["total_score"]

        self.assertGreater(new_score, old_score, "补齐能力后得分应上升")
        self.assertEqual(self.query("SELECT item_id,target_id,ability_score,interest_score,total_score,explanation_data "
                                    "FROM recommendation_item WHERE run_id=%s ORDER BY item_id", (old_run,)),
                         old_items, "历史推荐的分数与解释被改写")
        self.assertEqual(self.one("SELECT snapshot_data FROM profile_snapshot WHERE snapshot_id=%s",
                                  (old_snapshot["snapshot_id"],))["snapshot_data"],
                         old_snapshot["snapshot_data"], "历史画像快照被改写")

    # ---------- 15. 非空约束、默认值与自增主键 ----------
    def test_15_not_null_defaults_and_identity(self):
        not_null_cases = [
            ("account.role", "INSERT INTO account(login_name,password_hash,display_name) VALUES ('t_null','x','T')"),
            ("course.credits", "INSERT INTO course(course_code,course_name) VALUES ('T-NULL','缺学分')"),
            ("student_tag.tag_id", "INSERT INTO student_tag(level,student_id) VALUES (3,1)"),
            ("recommendation_target.publisher_id",
             "INSERT INTO recommendation_target(target_kind,headline,summary,mentor_id) "
             "VALUES ('mentor','缺发布人','测试说明',%s)"),
        ]
        for column, statement in not_null_cases:
            with self.subTest(column=column):
                params = (self.new_mentor("920"),) if "%s" in statement else ()
                self.expect_failure(statement, params, sqlstate=NOT_NULL_VIOLATION)

        # 默认值
        account = self.one("INSERT INTO account(login_name,password_hash,display_name,role) "
                           "VALUES ('t_default','x','默认值','student') RETURNING *")
        self.assertEqual(account["status"], "active", "账号状态应默认为启用")
        self.assertIsNotNone(account["created_at"])
        tag = self.one("INSERT INTO student_tag(level,student_id,tag_id) VALUES (2,1,4) RETURNING *")
        self.assertEqual(tag["review_status"], "pending", "新提交的能力应默认待审核")
        target = self.one("INSERT INTO recommendation_target(target_kind,headline,summary,mentor_id,publisher_id) "
                          "VALUES ('mentor','默认草稿','测试说明',%s,1) RETURNING *", (self.new_mentor("921"),))
        self.assertEqual(target["status"], "draft", "新机会应默认为草稿")
        self.assertIsNone(target["deadline"])

        # 自增主键：显式插入演示数据后，序列仍能继续向后分配
        max_before = self.one("SELECT max(account_id) AS m FROM account")["m"]
        self.assertGreater(self.new_account("t_identity", "student"), max_before)

        # 全部 23 张表的自增序列都已对齐到现有数据之后
        sequences = self.query(
            "SELECT c.relname AS table_name, a.attname AS column_name, "
            "pg_get_serial_sequence(c.oid::regclass::text, a.attname) AS sequence_name "
            "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "JOIN pg_attribute a ON a.attrelid = c.oid AND a.attidentity <> '' "
            "WHERE n.nspname = 'compass' ORDER BY c.relname")
        self.assertEqual(len(sequences), 23, "每张业务表都应有自增主键")
        for row in sequences:
            with self.subTest(table=row["table_name"]):
                state = self.one(sql.SQL("SELECT last_value, is_called FROM {}")
                                 .format(sql.Identifier(*row["sequence_name"].split("."))))
                max_id = self.one(sql.SQL("SELECT max({}) AS m FROM compass.{}")
                                  .format(sql.Identifier(row["column_name"]), sql.Identifier(row["table_name"])))["m"]
                next_value = state["last_value"] + (1 if state["is_called"] else 0)
                self.assertGreater(next_value, max_id or 0, "下一次分配的主键会与现有数据冲突")

        # GENERATED BY DEFAULT 允许显式指定主键（不影响上面的序列对齐结论，故放在最后）
        explicit = self.one("INSERT INTO account(account_id,login_name,password_hash,display_name,role) "
                            "VALUES (%s,'t_explicit','x','显式主键','student') RETURNING account_id", (max_before + 100,))["account_id"]
        self.assertEqual(explicit, max_before + 100)

        # 策略不存在时的行为
        snapshot = self.latest_snapshot()
        self.assertEqual(self.query("SELECT * FROM fn_score_profile(%s,999999)", (Jsonb(snapshot["snapshot_data"]),)), [],
                         "未知策略不应产生任何评分")
        self.expect_failure("SELECT fn_generate_recommendations(1,999999)", sqlstate=INVALID_PARAMETER)


if __name__ == "__main__":
    unittest.main(verbosity=2)
