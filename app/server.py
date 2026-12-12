"""Research Compass: a local Flask application backed by the course database."""

from datetime import date, datetime
from decimal import Decimal
from functools import wraps
import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets

# Reuse libpq from the PostgreSQL installation; keep these handles alive on Windows.
if os.name == "nt":
    _dll_handles = [os.add_dll_directory(path) for path in (
        os.environ.get("COMPASS_PG_BIN", r"D:\Program Files (x86)\PostgreSQL\bin"),
        r"D:\Program Files (x86)\PostgreSQL\pgAdmin 4\runtime",
    ) if Path(path).is_dir()]

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from flask import Flask, abort, g, jsonify, render_template, request, session
from flask.json.provider import DefaultJSONProvider
from werkzeug.exceptions import HTTPException


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime" / "app"
RUNTIME.mkdir(parents=True, exist_ok=True)
key_file = RUNTIME / "session.key"
if not key_file.exists():
    key_file.write_text(secrets.token_hex(32), encoding="ascii")


class AppJSON(DefaultJSONProvider):
    def default(self, value):
        if isinstance(value, Decimal):
            return float(value)
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        return super().default(value)


app = Flask(__name__)
app.json = AppJSON(app)
app.json.ensure_ascii = False
app.config.update(
    SECRET_KEY=key_file.read_text(encoding="ascii"),
    DATABASE_NAME=os.environ.get("COMPASS_DATABASE", "research_compass"),
    SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
)


def connect(database=None):
    return psycopg.connect(
        host="127.0.0.1", port=55433, user="compass_owner",
        dbname=database or app.config["DATABASE_NAME"], row_factory=dict_row,
        options="-c search_path=compass,public -c timezone=Asia/Shanghai",
    )


def rows(sql, params=()):
    return g.db.execute(sql, params).fetchall()


def one(sql, params=()):
    return g.db.execute(sql, params).fetchone()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def body():
    data = request.get_json()
    need(isinstance(data, dict), "请提交有效的表单数据")
    return data


def required(data, key, label):
    value = str(data.get(key, "")).strip()
    need(bool(value), f"请填写{label}")
    return value


def password_hash(password):
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 300000).hex()
    return f"pbkdf2_sha256$300000${salt}${digest}"


def password_matches(password, stored):
    _, iterations, salt, digest = stored.split("$")
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iterations)).hex()
    return hmac.compare_digest(candidate, digest)


@app.before_request
def same_origin_json():
    if request.path.startswith("/api/") and request.method in {"POST", "PUT", "DELETE"}:
        if not request.is_json:
            abort(415, "请使用 JSON 提交表单")
        origin = request.headers.get("Origin")
        if origin and origin.rstrip("/") != request.host_url.rstrip("/"):
            abort(403, "请求来源不匹配")


@app.errorhandler(HTTPException)
def http_error(error):
    if request.path.startswith("/api/"):
        return jsonify(error=error.description), error.code
    return error


@app.errorhandler(ValueError)
def value_error(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(psycopg.IntegrityError)
def integrity_error(error):
    if isinstance(error, psycopg.errors.UniqueViolation):
        return jsonify(error="该编号或关联已存在，请编辑现有记录"), 409
    if isinstance(error, psycopg.errors.ForeignKeyViolation):
        return jsonify(error="记录仍有关联，或引用对象不存在；请先检查相关材料"), 409
    return jsonify(error="请检查等级、分数、日期和资料来源是否符合要求"), 400


def authorized(*roles, consistent_read=False):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with connect() as db:
                g.db = db
                if consistent_read:
                    db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
                g.user = one("SELECT account_id,login_name,display_name,role,status FROM account WHERE account_id=%s", (session.get("account_id", 0),))
                if not g.user or g.user["status"] != "active":
                    abort(401, "请先登录")
                if roles and g.user["role"] not in roles:
                    abort(403, "当前角色无权执行此操作")
                if g.user["role"] in {"student", "mentor"}:
                    table, key = ("student", "student_id") if g.user["role"] == "student" else ("mentor", "mentor_id")
                    profile = one(f"SELECT {key} AS id FROM {table} WHERE account_id=%s", (g.user["account_id"],))
                    if not profile:
                        abort(403, "当前账户尚未建立业务档案")
                    g.profile_id = profile["id"]
                return jsonify(function(*args, **kwargs))
        return wrapped
    return decorate


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/login")
def login():
    data = body()
    with connect() as db:
        account = db.execute("SELECT * FROM account WHERE login_name=%s AND status='active'", (data.get("login_name", ""),)).fetchone()
        if not account or not password_matches(str(data.get("password", "")), account["password_hash"]):
            abort(401, "账号或密码不正确，或账户已停用")
        session.clear()
        session["account_id"] = account["account_id"]
        return jsonify(user={key: account[key] for key in ("account_id", "login_name", "display_name", "role")})


@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify(ok=True)


@app.get("/api/me")
@authorized()
def me():
    return g.user


AVATAR_DIR = ROOT / "app" / "static" / "uploads" / "avatars"
AVATAR_EXT = ("png", "jpg", "webp")


def image_ext(raw):
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "webp"
    raise ValueError("仅支持 PNG、JPG 或 WebP 图片")


def avatar_url(account_id):
    for ext in AVATAR_EXT:
        path = AVATAR_DIR / f"{account_id}.{ext}"
        if path.exists():
            return f"/static/uploads/avatars/{account_id}.{ext}?v={int(path.stat().st_mtime)}"
    return None


def account_payload():
    account = one("SELECT account_id,login_name,display_name,role,status,created_at FROM account WHERE account_id=%s", (g.user["account_id"],))
    data = dict(account)
    data["avatar_url"] = avatar_url(account["account_id"])
    if account["role"] == "student":
        data["profile"] = one("SELECT student_no,major,cohort,bio FROM student WHERE student_id=%s", (g.profile_id,))
    elif account["role"] == "mentor":
        data["profile"] = one("SELECT staff_no,department,title,bio FROM mentor WHERE mentor_id=%s", (g.profile_id,))
    else:
        data["profile"] = None
    return data


@app.get("/api/account")
@authorized()
def account_info():
    return account_payload()


@app.put("/api/account")
@authorized()
def update_account():
    data = body()
    name = required(data, "display_name", "姓名")
    need(len(name) <= 80, "姓名请控制在 80 个字以内")
    g.db.execute("UPDATE account SET display_name=%s WHERE account_id=%s", (name, g.user["account_id"]))
    if g.user["role"] == "student":
        try:
            cohort = int(data.get("cohort") or 0)
        except (TypeError, ValueError):
            raise ValueError("请填写有效的年级")
        need(1950 <= cohort <= 2100, "年级应在 1950—2100 之间")
        number = required(data, "student_no", "学号")
        need(len(number) <= 32, "学号请控制在 32 个字符以内")
        bio = str(data.get("bio", "")).strip()
        need(len(bio) <= 300, "个人介绍请控制在 300 个字以内")
        g.db.execute("UPDATE student SET student_no=%s,major=%s,cohort=%s,bio=%s WHERE student_id=%s",
                     (number, required(data, "major", "专业"), cohort, bio, g.profile_id))
    elif g.user["role"] == "mentor":
        number = required(data, "staff_no", "教师编号")
        need(len(number) <= 32, "教师编号请控制在 32 个字符以内")
        bio = required(data, "bio", "研究方向介绍")
        need(len(bio) <= 300, "研究方向介绍请控制在 300 个字以内")
        g.db.execute("UPDATE mentor SET staff_no=%s,department=%s,title=%s,bio=%s WHERE mentor_id=%s",
                     (number, required(data, "department", "院系或单位"), required(data, "title", "职称"), bio, g.profile_id))
    return account_payload()


@app.post("/api/account/avatar")
@authorized()
def upload_avatar():
    data = body()
    url = str(data.get("data_url", ""))
    need(url.startswith("data:image/") and ";base64," in url, "请上传图片文件")
    try:
        raw = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
    except Exception:
        raise ValueError("图片内容无法解析")
    need(len(raw) <= 1_500_000, "图片请控制在 1.5MB 以内")
    ext = image_ext(raw)
    AVATAR_DIR.mkdir(parents=True, exist_ok=True)
    for old in AVATAR_DIR.glob(f"{g.user['account_id']}.*"):
        old.unlink()
    (AVATAR_DIR / f"{g.user['account_id']}.{ext}").write_bytes(raw)
    return {"ok": True, "avatar_url": avatar_url(g.user["account_id"])}


def catalog():
    return {
        "courses": rows("SELECT * FROM course ORDER BY course_id"),
        "competitions": rows("SELECT * FROM competition ORDER BY competition_id"),
        "projects": rows("SELECT p.*,a.display_name AS mentor_name FROM research_project p LEFT JOIN mentor m ON m.mentor_id=p.mentor_id LEFT JOIN account a ON a.account_id=m.account_id ORDER BY project_id"),
        "mentors": rows("SELECT m.*,a.display_name FROM mentor m JOIN account a ON a.account_id=m.account_id WHERE a.status='active' ORDER BY mentor_id"),
        "tags": rows("SELECT t.*,c.category_code,c.category_name FROM tag t JOIN tag_category c ON c.category_id=t.category_id ORDER BY t.tag_id"),
        "categories": rows("SELECT * FROM tag_category ORDER BY category_id"),
    }


RECORDS = {
    "course": ("course_record", "course_record_id", "course_id", ("term", "grade")),
    "competition": ("competition_record", "competition_record_id", "competition_id", ("member_role", "award", "participated_on")),
    "research": ("research_record", "research_record_id", "project_id", ("member_role", "contribution", "joined_on", "left_on")),
}


def student_records(student_id):
    return {
        "course": rows("SELECT r.*,c.course_name,c.credits FROM course_record r JOIN course c USING(course_id) WHERE r.student_id=%s ORDER BY r.course_record_id DESC", (student_id,)),
        "competition": rows("SELECT r.*,c.competition_name,c.season FROM competition_record r JOIN competition c USING(competition_id) WHERE r.student_id=%s ORDER BY r.competition_record_id DESC", (student_id,)),
        "research": rows("SELECT r.*,p.project_title,p.research_direction FROM research_record r JOIN research_project p USING(project_id) WHERE r.student_id=%s ORDER BY r.research_record_id DESC", (student_id,)),
    }


def tag_records(student_id=None):
    result = rows("SELECT st.*,t.tag_name,c.category_code,c.category_name,a.display_name AS student_name FROM student_tag st JOIN tag t USING(tag_id) JOIN tag_category c USING(category_id) JOIN student s USING(student_id) JOIN account a ON a.account_id=s.account_id " + ("WHERE st.student_id=%s " if student_id else "") + "ORDER BY (st.review_status='pending') DESC,st.submitted_at DESC", (student_id,) if student_id else ())
    ids = [r["student_tag_id"] for r in result]
    evidence = rows("""SELECT e.*,COALESCE(c.course_name,co.competition_name,p.project_title,'自主提交材料') AS source_title,
        CASE WHEN cr.course_record_id IS NOT NULL THEN jsonb_build_object('grade',cr.grade,'term',cr.term)
             WHEN cc.competition_record_id IS NOT NULL THEN jsonb_build_object('award',cc.award,'member_role',cc.member_role)
             WHEN rr.research_record_id IS NOT NULL THEN jsonb_build_object('contribution',rr.contribution,'member_role',rr.member_role)
             ELSE '{}'::jsonb END AS source_data
        FROM tag_evidence e JOIN student_tag st USING(student_tag_id)
        LEFT JOIN course_record cr ON cr.course_record_id=e.course_record_id AND cr.student_id=st.student_id LEFT JOIN course c ON c.course_id=cr.course_id
        LEFT JOIN competition_record cc ON cc.competition_record_id=e.competition_record_id AND cc.student_id=st.student_id LEFT JOIN competition co ON co.competition_id=cc.competition_id
        LEFT JOIN research_record rr ON rr.research_record_id=e.research_record_id AND rr.student_id=st.student_id LEFT JOIN research_project p ON p.project_id=rr.project_id
        WHERE e.student_tag_id=ANY(%s) ORDER BY e.evidence_id""", (ids,)) if ids else []
    reviews = rows("SELECT r.*,a.display_name AS reviewer_name FROM tag_review r JOIN account a ON a.account_id=r.reviewer_id WHERE student_tag_id=ANY(%s) ORDER BY review_id DESC", (ids,)) if ids else []
    for item in result:
        item["evidence"] = [e for e in evidence if e["student_tag_id"] == item["student_tag_id"]]
        item["reviews"] = [r for r in reviews if r["student_tag_id"] == item["student_tag_id"]]
    return result


def recommendations(student_id, run_id=None):
    if run_id is None:
        found = one("SELECT max(r.run_id) AS run_id FROM recommendation_run r JOIN profile_snapshot p USING(snapshot_id) WHERE p.student_id=%s", (student_id,))
        run_id = found["run_id"]
    if not run_id:
        return {"run": None, "items": []}
    run = one("SELECT r.*,p.student_id,p.version_no,p.created_at,pol.version_code FROM recommendation_run r JOIN profile_snapshot p USING(snapshot_id) JOIN recommendation_policy pol USING(policy_id) WHERE r.run_id=%s AND p.student_id=%s", (run_id, student_id))
    if not run:
        abort(404, "推荐记录不存在")
    items = rows("""SELECT v.*,COALESCE(v.explanation_data->>'summary',t.summary) AS summary,
        t.status AS target_status,
        t.status='published' AND (t.deadline IS NULL OR t.deadline>CURRENT_TIMESTAMP) AS available,
        (SELECT f.action FROM recommendation_feedback f WHERE f.item_id=v.item_id AND f.action<>'click' ORDER BY f.occurred_at DESC,f.feedback_id DESC LIMIT 1) AS attitude
        FROM v_ranked_recommendations v JOIN recommendation_target t USING(target_id)
        WHERE v.run_id=%s AND v.student_id=%s ORDER BY rank_no""", (run_id, student_id))
    return {"run": run, "items": items}


@app.get("/api/student/workspace")
@authorized("student")
def student_workspace():
    sid = g.profile_id
    return {
        "user": g.user, "catalog": catalog(),
        "portrait": one("SELECT * FROM v_student_portrait WHERE student_id=%s", (sid,)),
        "records": student_records(sid), "tags": tag_records(sid),
        "grants": rows("SELECT g.*,a.display_name AS mentor_name FROM privacy_grant g JOIN mentor m USING(mentor_id) JOIN account a ON a.account_id=m.account_id WHERE g.student_id=%s ORDER BY mentor_id,scope", (sid,)),
        "snapshots": rows("SELECT p.*,r.run_id FROM profile_snapshot p LEFT JOIN recommendation_run r USING(snapshot_id) WHERE p.student_id=%s ORDER BY version_no DESC", (sid,)),
        "recommendations": recommendations(sid),
        "policy": one("SELECT * FROM recommendation_policy WHERE is_active"),
    }


@app.put("/api/student/profile")
@authorized("student")
def save_student_profile():
    data = body()
    g.db.execute("UPDATE student SET bio=%s WHERE student_id=%s", (str(data.get("bio", "")).strip(), g.profile_id))
    return {"ok": True}


@app.route("/api/student/records/<kind>", methods=["POST"])
@app.route("/api/student/records/<kind>/<int:record_id>", methods=["PUT", "DELETE"])
@authorized("student")
def save_record(kind, record_id=None):
    if kind not in RECORDS:
        abort(404)
    table, pk, foreign, fields = RECORDS[kind]
    if record_id is not None and not one(f"SELECT {pk} FROM {table} WHERE {pk}=%s AND student_id=%s", (record_id, g.profile_id)):
        abort(404, "经历不存在")
    if request.method == "DELETE":
        g.db.execute(f"DELETE FROM {table} WHERE {pk}=%s AND student_id=%s", (record_id, g.profile_id))
    else:
        data = body()
        values = [int(data.get(foreign, 0))] + [None if data.get(field) in ("", None) else data[field] for field in fields]
        need(all(value is not None for key, value in zip((foreign,) + fields, values) if key != "left_on"), "请填写完整的经历信息")
        if record_id is None:
            columns = ("student_id", foreign) + fields
            record = one(f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join(['%s']*len(columns))}) RETURNING {pk}", [g.profile_id] + values)
            record_id = record[pk]
        else:
            assignments = ",".join(f"{field}=%s" for field in (foreign,) + fields)
            g.db.execute(f"UPDATE {table} SET {assignments} WHERE {pk}=%s AND student_id=%s", values + [record_id, g.profile_id])
            g.db.execute(f"UPDATE student_tag SET review_status='pending',submitted_at=CURRENT_TIMESTAMP WHERE student_id=%s AND student_tag_id IN (SELECT student_tag_id FROM tag_evidence WHERE {pk}=%s)", (g.profile_id, record_id))
    return {"ok": True, "record_id": record_id}


@app.put("/api/student/tags/<int:tag_id>")
@authorized("student")
def submit_tag(tag_id):
    data = body()
    level = int(data.get("level", 0))
    need(1 <= level <= 5, "能力等级应为 1—5")
    evidence = data.get("evidence", [])
    need(bool(evidence), "请至少提交一条证据")
    prepared = []
    for item in evidence:
        kind = item.get("kind", "self")
        source_id = int(item.get("source_id") or 0)
        need(kind in {"self", *RECORDS}, "请选择有效的证据类型")
        if kind != "self":
            table, pk, _, _ = RECORDS[kind]
            need(bool(one(f"SELECT {pk} FROM {table} WHERE {pk}=%s AND student_id=%s", (source_id, g.profile_id))), "请选择自己的经历作为证据")
        prepared.append((kind, required(item, "description", "证据说明"), source_id))
    tag = one("""INSERT INTO student_tag(student_id,tag_id,level) VALUES(%s,%s,%s)
        ON CONFLICT(student_id,tag_id) DO UPDATE SET level=excluded.level,review_status='pending',submitted_at=CURRENT_TIMESTAMP RETURNING student_tag_id""", (g.profile_id, tag_id, level))
    stid = tag["student_tag_id"]
    g.db.execute("DELETE FROM tag_evidence WHERE student_tag_id=%s", (stid,))
    for kind, description, source_id in prepared:
        g.db.execute("INSERT INTO tag_evidence(student_tag_id,evidence_kind,description,course_record_id,competition_record_id,research_record_id) VALUES(%s,%s,%s,%s,%s,%s)",
                     (stid, kind, description, source_id if kind == "course" else None, source_id if kind == "competition" else None, source_id if kind == "research" else None))
    return {"ok": True, "student_tag_id": stid}


@app.put("/api/student/interests")
@authorized("student")
def save_interests():
    interests = body().get("interests", [])
    g.db.execute("DELETE FROM student_interest WHERE student_id=%s", (g.profile_id,))
    for item in interests:
        priority = int(item.get("priority", 0))
        need(1 <= priority <= 5, "兴趣优先级应为 1—5")
        g.db.execute("INSERT INTO student_interest(student_id,tag_id,priority) VALUES(%s,%s,%s)", (g.profile_id, int(item["tag_id"]), priority))
    return {"ok": True}


@app.get("/api/student/recommendations")
@authorized("student")
def get_recommendations():
    return recommendations(g.profile_id, request.args.get("run_id", type=int))


@app.post("/api/student/recommendations")
@authorized("student")
def generate_recommendations():
    run_id = one("SELECT fn_generate_recommendations(%s) AS run_id", (g.profile_id,))["run_id"]
    return recommendations(g.profile_id, run_id)


@app.post("/api/student/feedback")
@authorized("student")
def feedback():
    data = body()
    item_id = int(data.get("item_id", 0))
    need(data.get("action") in {"click", "interested", "not_interested"}, "请选择有效的反馈")
    if not one("SELECT item_id FROM v_ranked_recommendations WHERE item_id=%s AND student_id=%s", (item_id, g.profile_id)):
        abort(404, "推荐结果不存在")
    g.db.execute("INSERT INTO recommendation_feedback(item_id,action,reason) VALUES(%s,%s,%s)", (item_id, data["action"], str(data.get("reason", "")).strip() or None))
    return {"ok": True}


@app.post("/api/student/simulate")
@authorized("student", consistent_read=True)
def simulate():
    data = body()
    profile = one("SELECT * FROM v_student_portrait WHERE student_id=%s", (g.profile_id,))
    policy = one("SELECT * FROM recommendation_policy WHERE is_active")
    need(bool(policy), "请先配置启用的推荐策略")
    # Controls and both rankings use one database snapshot, even during concurrent edits.
    def score(portrait):
        return rows("""SELECT * FROM fn_score_profile(%s,%s)
                      ORDER BY total_score DESC, target_id""", (Jsonb(portrait), policy["policy_id"]))

    baseline = score(profile)
    submissions = rows("""SELECT tag_id,level,review_status FROM student_tag
                          WHERE student_id=%s ORDER BY tag_id""", (g.profile_id,))
    basis = hashlib.sha256(app.json.dumps([policy["policy_id"], baseline, submissions],
                                         sort_keys=True).encode()).hexdigest()
    updated = bool(data.get("basis") and data["basis"] != basis)
    overrides = {} if updated else data.get("overrides", {})
    changed = []
    projected = baseline
    if overrides:
        abilities = {t["tag_id"]: t for t in profile["approved_tags"]}
        tags = {t["tag_id"]: t for t in rows("SELECT tag_id,tag_name,tag_code FROM tag")}
        for key, value in overrides.items():
            tag_id, level = int(key), int(value)
            need(tag_id in tags and 0 <= level <= 5, "试算等级应为 0—5，且使用已有标签")
            old_level = abilities.get(tag_id, {}).get("level", 0)
            if old_level != level:
                changed.append({"tag_id": tag_id, "tag_name": tags[tag_id]["tag_name"], "before": old_level, "after": level})
                abilities[tag_id] = {**abilities.get(tag_id, tags[tag_id]), "level": level, "evidence": []}
        if changed:
            projected = score({**profile, "approved_tags": list(abilities.values())})

    old = {item["target_id"]: (i, item) for i, item in enumerate(baseline, 1)}
    for rank, item in enumerate(projected, 1):
        before_rank, previous = old[item["target_id"]]
        item.update(before_score=previous["total_score"], before_rank=before_rank, after_rank=rank,
                    before_ability=previous["ability_score"], delta=item["total_score"]-previous["total_score"])
    return {"items": projected, "changes": changed, "policy": policy, "basis": basis,
            "updated": updated, "submissions": submissions}


@app.put("/api/student/grants/<int:mentor_id>")
@authorized("student")
def save_grants(mentor_id):
    data = body()
    scopes = set(data.get("scopes", []))
    need(scopes <= {"profile", "course", "competition", "research"}, "请选择有效的资料范围")
    expires = datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None
    if expires:
        need(expires.timestamp() > datetime.now().timestamp(), "到期时间应晚于现在")
    for scope in ("profile", "course", "competition", "research"):
        if scope in scopes:
            g.db.execute("""INSERT INTO privacy_grant(student_id,mentor_id,scope,expires_at) VALUES(%s,%s,%s,%s)
                ON CONFLICT(student_id,mentor_id,scope) DO UPDATE SET granted_at=CURRENT_TIMESTAMP,expires_at=excluded.expires_at,revoked_at=NULL""", (g.profile_id, mentor_id, scope, expires))
        else:
            g.db.execute("UPDATE privacy_grant SET revoked_at=CURRENT_TIMESTAMP WHERE student_id=%s AND mentor_id=%s AND scope=%s AND revoked_at IS NULL", (g.profile_id, mentor_id, scope))
    return {"ok": True}


def target_records(owner=None):
    return rows("""WITH latest AS (
        SELECT DISTINCT ON(ps.student_id,i.target_id) ps.student_id,i.target_id,f.action
        FROM recommendation_feedback f JOIN recommendation_item i USING(item_id)
        JOIN recommendation_run r USING(run_id) JOIN profile_snapshot ps USING(snapshot_id)
        WHERE f.action<>'click' ORDER BY ps.student_id,i.target_id,f.occurred_at DESC,f.feedback_id DESC
    ) SELECT t.*,a.display_name AS publisher_name,
        COALESCE((SELECT jsonb_agg(jsonb_build_object('tag_id',tr.tag_id,'tag_name',tg.tag_name,'required_level',tr.required_level,'importance',tr.importance) ORDER BY tr.importance DESC,tr.tag_id) FROM target_requirement tr JOIN tag tg USING(tag_id) WHERE tr.target_id=t.target_id),'[]'::jsonb) AS requirements,
        (SELECT count(*) FROM recommendation_feedback f JOIN recommendation_item i USING(item_id) WHERE i.target_id=t.target_id AND f.action='click') AS clicks,
        (SELECT count(*) FROM latest l WHERE l.target_id=t.target_id AND l.action='interested') AS interested,
        (SELECT count(*) FROM latest l WHERE l.target_id=t.target_id AND l.action='not_interested') AS not_interested
        FROM recommendation_target t JOIN account a ON a.account_id=t.publisher_id """ + ("WHERE t.publisher_id=%s " if owner else "") + "ORDER BY t.target_id", (owner,) if owner else ())


def own_target(target_id):
    target = one("SELECT * FROM recommendation_target WHERE target_id=%s", (target_id,))
    if not target:
        abort(404, "推荐对象不存在")
    if g.user["role"] != "admin" and target["publisher_id"] != g.user["account_id"]:
        abort(403, "只能管理自己发布的机会")
    return target


@app.route("/api/targets", methods=["POST"])
@app.route("/api/targets/<int:target_id>", methods=["PUT"])
@authorized("mentor", "admin")
def save_target(target_id=None):
    old = own_target(target_id) if target_id else None
    data = body()
    kind, source_id = data.get("target_kind"), int(data.get("source_id", 0))
    need(kind in {"mentor", "project", "competition"}, "请选择机会类型")
    if g.user["role"] == "mentor":
        if kind == "mentor":
            need(source_id == g.profile_id, "只能发布自己的导师招募")
        elif kind == "project":
            need(bool(one("SELECT project_id FROM research_project WHERE project_id=%s AND mentor_id=%s", (source_id, g.profile_id))), "只能发布自己指导的课题")
    status = data.get("status", "draft")
    need(status in {"draft", "published", "closed"}, "请选择有效状态")
    requirements = data.get("requirements", [])
    need(status != "published" or bool(requirements), "发布前请至少配置一项标签要求")
    for item in requirements:
        need(1 <= int(item.get("required_level", 0)) <= 5 and 1 <= int(item.get("importance", 0)) <= 5, "要求等级和重要性应为 1—5")
    values = (kind, required(data, "headline", "机会标题"), required(data, "summary", "机会简介"), status,
              data.get("deadline") or None, source_id if kind == "mentor" else None,
              source_id if kind == "project" else None, source_id if kind == "competition" else None)
    if old:
        g.db.execute("UPDATE recommendation_target SET target_kind=%s,headline=%s,summary=%s,status=%s,deadline=%s,mentor_id=%s,project_id=%s,competition_id=%s WHERE target_id=%s", (*values, target_id))
        g.db.execute("DELETE FROM target_requirement WHERE target_id=%s", (target_id,))
    else:
        target_id = one("INSERT INTO recommendation_target(target_kind,headline,summary,status,deadline,mentor_id,project_id,competition_id,publisher_id) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING target_id", (*values, g.user["account_id"]))["target_id"]
    for item in requirements:
        g.db.execute("INSERT INTO target_requirement(target_id,tag_id,required_level,importance) VALUES(%s,%s,%s,%s)", (target_id, int(item["tag_id"]), int(item["required_level"]), int(item["importance"])))
    return {"ok": True, "target_id": target_id}


@app.post("/api/targets/<int:target_id>/close")
@authorized("mentor", "admin")
def close_target(target_id):
    own_target(target_id)
    g.db.execute("UPDATE recommendation_target SET status='closed' WHERE target_id=%s", (target_id,))
    return {"ok": True}


@app.route("/api/projects", methods=["POST"])
@app.route("/api/projects/<int:project_id>", methods=["PUT"])
@authorized("mentor", "admin")
def save_project(project_id=None):
    data = body()
    if project_id and g.user["role"] == "mentor":
        if not one("SELECT project_id FROM research_project WHERE project_id=%s AND mentor_id=%s", (project_id, g.profile_id)):
            abort(403, "只能编辑自己的课题")
    mentor_id = g.profile_id if g.user["role"] == "mentor" else int(data.get("mentor_id") or 0) or None
    values = (required(data, "project_title", "课题名称"), required(data, "research_direction", "研究方向"),
              required(data, "summary", "课题简介"), data.get("status", "ongoing"), required(data, "starts_on", "开始日期"), data.get("ends_on") or None, mentor_id)
    if project_id:
        g.db.execute("UPDATE research_project SET project_title=%s,research_direction=%s,summary=%s,status=%s,starts_on=%s,ends_on=%s,mentor_id=%s WHERE project_id=%s", (*values, project_id))
    else:
        project_id = one("INSERT INTO research_project(project_title,research_direction,summary,status,starts_on,ends_on,mentor_id) VALUES(%s,%s,%s,%s,%s,%s,%s) RETURNING project_id", values)["project_id"]
    return {"ok": True, "project_id": project_id}


def authorized_students():
    return rows("""SELECT gr.student_id,array_agg(gr.scope ORDER BY gr.scope) AS scopes,
        jsonb_object_agg(gr.scope,gr.expires_at) AS expires,
        max(CASE WHEN gr.scope='profile' THEN a.display_name ELSE NULL END) AS display_name
        FROM privacy_grant gr JOIN student s USING(student_id) JOIN account a ON a.account_id=s.account_id
        WHERE gr.mentor_id=%s AND gr.revoked_at IS NULL AND (gr.expires_at IS NULL OR gr.expires_at>CURRENT_TIMESTAMP)
        GROUP BY gr.student_id ORDER BY gr.student_id""", (g.profile_id,))


@app.get("/api/mentor/workspace")
@authorized("mentor")
def mentor_workspace():
    return {"user": g.user, "catalog": catalog(), "targets": target_records(g.user["account_id"]),
            "students": authorized_students(), "profile": one("SELECT * FROM mentor WHERE mentor_id=%s", (g.profile_id,))}


@app.get("/api/mentor/students/<int:student_id>")
@authorized("mentor")
def mentor_student(student_id):
    grants = rows("SELECT scope FROM privacy_grant WHERE mentor_id=%s AND student_id=%s AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at>CURRENT_TIMESTAMP)", (g.profile_id, student_id))
    scopes = {row["scope"] for row in grants}
    if not scopes:
        abort(404, "该学生尚未向你授权，或授权已撤销/到期")
    result = {"student_id": student_id, "scopes": sorted(scopes)}
    if "profile" in scopes:
        profile = one("SELECT * FROM v_student_portrait WHERE student_id=%s", (student_id,))
        for tag in profile["approved_tags"]:
            tag["evidence_count"] = len(tag.get("evidence") or [])
            tag.pop("evidence", None)
        result["profile"] = profile
    record_data = student_records(student_id)
    result["records"] = {kind: record_data[kind] for kind in RECORDS if kind in scopes}
    return result


@app.put("/api/mentor/profile")
@authorized("mentor")
def mentor_profile():
    data = body()
    g.db.execute("UPDATE mentor SET department=%s,title=%s,bio=%s WHERE mentor_id=%s", (required(data, "department", "院系或单位"), required(data, "title", "职称"), required(data, "bio", "研究方向介绍"), g.profile_id))
    return {"ok": True}


def portrait_rows():
    result = rows("SELECT * FROM v_student_portrait ORDER BY student_id")
    for item in result:
        for tag in item["approved_tags"]:
            tag["evidence_count"] = len(tag.get("evidence") or [])
            tag.pop("evidence", None)
    return result


def feedback_log(limit=60):
    return rows("""SELECT f.feedback_id, f.action, f.reason, f.occurred_at,
        a.display_name AS student_name, i.explanation_data->>'headline' AS headline,
        i.explanation_data->>'target_kind' AS target_kind
        FROM recommendation_feedback f
        JOIN recommendation_item i ON i.item_id = f.item_id
        JOIN recommendation_run r ON r.run_id = i.run_id
        JOIN profile_snapshot ps ON ps.snapshot_id = r.snapshot_id
        JOIN student s ON s.student_id = ps.student_id
        JOIN account a ON a.account_id = s.account_id
        ORDER BY f.occurred_at DESC, f.feedback_id DESC LIMIT %s""", (limit,))


@app.get("/api/admin/workspace")
@authorized("admin")
def admin_workspace():
    return {
        "user": g.user, "catalog": catalog(), "targets": target_records(), "reviews": tag_records(),
        "counts": one("SELECT (SELECT count(*) FROM student) AS students,(SELECT count(*) FROM mentor) AS mentors,(SELECT count(*) FROM student_tag WHERE review_status='pending') AS pending,(SELECT count(*) FROM recommendation_run) AS runs,(SELECT count(*) FROM recommendation_feedback WHERE action='click') AS clicks"),
        "policies": rows("SELECT * FROM recommendation_policy ORDER BY policy_id DESC"),
        "accounts": rows("SELECT a.account_id,a.login_name,a.display_name,a.role,a.status,s.student_no,m.staff_no FROM account a LEFT JOIN student s USING(account_id) LEFT JOIN mentor m USING(account_id) ORDER BY a.account_id"),
        "portraits": portrait_rows(),
        "feedback": feedback_log(),
    }


@app.post("/api/admin/reviews/<int:student_tag_id>")
@authorized("admin")
def review_tag(student_tag_id):
    data = body()
    tag = one("SELECT * FROM student_tag WHERE student_tag_id=%s FOR UPDATE", (student_tag_id,))
    if not tag:
        abort(404, "能力申报不存在")
    need(tag["review_status"] == "pending", "这条申报已处理，请刷新后查看")
    decision = data.get("decision")
    need(decision in {"approved", "rejected"}, "请选择通过或驳回")
    g.db.execute("INSERT INTO tag_review(student_tag_id,reviewer_id,decision,comment) VALUES(%s,%s,%s,%s)", (student_tag_id, g.user["account_id"], decision, required(data, "comment", "审核意见")))
    return {"ok": True}


@app.post("/api/admin/policies")
@authorized("admin")
def create_policy():
    data = body()
    ability = Decimal(str(data.get("ability_weight", "0.8")))
    need(ability.is_finite() and 0 <= ability <= 1, "能力权重应在 0—1 之间")
    g.db.execute("UPDATE recommendation_policy SET is_active=false WHERE is_active")
    policy = one("INSERT INTO recommendation_policy(version_code,policy_name,ability_weight,interest_weight,is_active) VALUES(%s,%s,%s,%s,true) RETURNING policy_id", (required(data, "version_code", "版本号"), required(data, "policy_name", "策略名称"), ability, 1-ability))
    return {"ok": True, **policy}


@app.route("/api/admin/tags", methods=["POST"])
@app.route("/api/admin/tags/<int:tag_id>", methods=["PUT"])
@authorized("admin")
def save_catalog_tag(tag_id=None):
    data = body()
    values = (int(data.get("category_id", 0)), required(data, "tag_code", "标签代码"), required(data, "tag_name", "标签名称"), required(data, "description", "等级说明"))
    if tag_id:
        g.db.execute("UPDATE tag SET category_id=%s,tag_code=%s,tag_name=%s,description=%s WHERE tag_id=%s", (*values, tag_id))
    else:
        tag_id = one("INSERT INTO tag(category_id,tag_code,tag_name,description) VALUES(%s,%s,%s,%s) RETURNING tag_id", values)["tag_id"]
    return {"ok": True, "tag_id": tag_id}


@app.route("/api/admin/catalog/<kind>", methods=["POST"])
@app.route("/api/admin/catalog/<kind>/<int:item_id>", methods=["PUT"])
@authorized("admin")
def save_catalog(kind, item_id=None):
    definitions = {
        "course": ("course", "course_id", ("course_code", "course_name", "credits")),
        "competition": ("competition", "competition_id", ("competition_name", "competition_level", "season", "organizer")),
    }
    if kind not in definitions:
        abort(404)
    table, pk, fields = definitions[kind]
    data = body()
    values = [required(data, field, "目录信息") for field in fields]
    if item_id:
        g.db.execute(f"UPDATE {table} SET {','.join(f'{field}=%s' for field in fields)} WHERE {pk}=%s", values+[item_id])
    else:
        item_id = one(f"INSERT INTO {table} ({','.join(fields)}) VALUES ({','.join(['%s']*len(fields))}) RETURNING {pk}", values)[pk]
    return {"ok": True, "item_id": item_id}


@app.post("/api/admin/accounts")
@authorized("admin")
def create_account():
    data = body()
    role = data.get("role")
    need(role in {"student", "mentor"}, "请选择学生或导师")
    password = required(data, "password", "初始密码")
    need(len(password) >= 8, "初始密码至少 8 位")
    account_id = one("INSERT INTO account(login_name,password_hash,display_name,role) VALUES(%s,%s,%s,%s) RETURNING account_id", (required(data, "login_name", "登录名"), password_hash(password), required(data, "display_name", "姓名"), role))["account_id"]
    if role == "student":
        g.db.execute("INSERT INTO student(account_id,student_no,major,cohort,bio) VALUES(%s,%s,%s,%s,'')", (account_id, required(data, "student_no", "学号"), required(data, "major", "专业"), int(data.get("cohort", 2026))))
    else:
        g.db.execute("INSERT INTO mentor(account_id,staff_no,department,title,bio) VALUES(%s,%s,%s,%s,%s)", (account_id, required(data, "staff_no", "教师编号"), required(data, "department", "院系或单位"), data.get("title", "导师"), data.get("bio", "")))
    return {"ok": True, "account_id": account_id}


@app.put("/api/admin/accounts/<int:account_id>/status")
@authorized("admin")
def account_status(account_id):
    status = body().get("status")
    need(status in {"active", "disabled"}, "请选择有效状态")
    g.db.execute("UPDATE account SET status=%s WHERE account_id=%s AND role<>'admin'", (status, account_id))
    return {"ok": True}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("COMPASS_PORT", "8008")), debug=False, threaded=True)
