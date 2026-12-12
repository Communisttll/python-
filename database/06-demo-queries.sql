-- 在 pgAdmin 4 的 research_compass Query Tool 中查看。

-- 数据库对象：23 张业务表、3 个视图。
SELECT table_type,count(*) FROM information_schema.tables
WHERE table_schema='compass' GROUP BY table_type;

-- 当前画像：已审核能力与个人兴趣分开。
SELECT student_id,display_name,course_count,competition_count,research_count,approved_tags,interests
FROM compass.v_student_portrait ORDER BY student_id;

-- 示例学生最近一次正式推荐。
SELECT rank_no,explanation_data->>'headline' AS opportunity,ability_score,interest_score,total_score
FROM compass.v_ranked_recommendations
WHERE student_id=1 AND run_id=(SELECT max(run_id) FROM compass.v_ranked_recommendations WHERE student_id=1)
ORDER BY rank_no;

-- 查看指定课题的匹配项、证据与能力差距。
SELECT jsonb_pretty(explanation_data)
FROM compass.v_ranked_recommendations
WHERE student_id=1 AND target_id=201 ORDER BY run_id DESC LIMIT 1;

-- 核对同一课题的历次正式得分。试算不增加行。
SELECT version_no, rank_no, ability_score, interest_score, total_score,
       explanation_data ->> 'policy_version' AS policy_version
FROM compass.v_ranked_recommendations
WHERE student_id = 1 AND target_id = 201
ORDER BY version_no;

-- 历史画像、策略和推荐批次的关系。
SELECT ps.student_id,ps.version_no,r.run_id,p.version_code,r.generated_at
FROM compass.recommendation_run r
JOIN compass.profile_snapshot ps ON ps.snapshot_id=r.snapshot_id
JOIN compass.recommendation_policy p ON p.policy_id=r.policy_id
ORDER BY ps.student_id,ps.version_no;

-- 指定导师当前获授权的画像摘要。
SELECT mentor_id,student_id,display_name,approved_tags
FROM compass.v_authorized_student_profile WHERE mentor_id=1;

-- 查看机会检索的实际执行计划。
EXPLAIN (ANALYZE,BUFFERS)
SELECT target_id,headline FROM compass.recommendation_target
WHERE status='published' AND target_kind='project'
  AND (deadline IS NULL OR deadline>CURRENT_TIMESTAMP)
ORDER BY deadline NULLS LAST LIMIT 10;
