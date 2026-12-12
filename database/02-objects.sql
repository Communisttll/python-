-- 在 pgAdmin 4 中连接 research_compass，执行本文件。
BEGIN;
SET LOCAL search_path = compass, public;
SET LOCAL TIME ZONE 'Asia/Shanghai';

CREATE OR REPLACE VIEW compass.v_student_portrait AS
SELECT s.student_id, s.student_no, a.display_name, s.major, s.cohort, s.bio,
       (SELECT count(*) FROM compass.course_record cr WHERE cr.student_id = s.student_id) AS course_count,
       (SELECT count(*) FROM compass.competition_record cr WHERE cr.student_id = s.student_id) AS competition_count,
       (SELECT count(*) FROM compass.research_record rr WHERE rr.student_id = s.student_id) AS research_count,
       COALESCE((
           SELECT jsonb_agg(jsonb_build_object(
               'tag_id', t.tag_id, 'tag_name', t.tag_name, 'tag_code', t.tag_code,
               'category', tc.category_code, 'level', st.level,
               'evidence', COALESCE((
                   SELECT jsonb_agg(jsonb_build_object(
                       'evidence_id', e.evidence_id, 'kind', e.evidence_kind, 'description', e.description,
                       'course_record_id', e.course_record_id,
                       'competition_record_id', e.competition_record_id,
                       'research_record_id', e.research_record_id
                   ) ORDER BY e.evidence_id)
                   FROM compass.tag_evidence e WHERE e.student_tag_id = st.student_tag_id
               ), '[]'::jsonb)
           ) ORDER BY t.tag_id)
           FROM compass.student_tag st
           JOIN compass.tag t ON t.tag_id = st.tag_id
           JOIN compass.tag_category tc ON tc.category_id = t.category_id
           WHERE st.student_id = s.student_id AND st.review_status = 'approved'
       ), '[]'::jsonb) AS approved_tags,
       COALESCE((
           SELECT jsonb_agg(jsonb_build_object(
               'tag_id', t.tag_id, 'tag_name', t.tag_name, 'priority', si.priority
           ) ORDER BY t.tag_id)
           FROM compass.student_interest si JOIN compass.tag t ON t.tag_id = si.tag_id
           WHERE si.student_id = s.student_id
       ), '[]'::jsonb) AS interests
FROM compass.student s JOIN compass.account a ON a.account_id = s.account_id;

COMMENT ON VIEW compass.v_student_portrait IS '实时画像宽表：经历统计、已审核能力和个人兴趣；详情仍来自规范化业务表';

CREATE OR REPLACE VIEW compass.v_authorized_student_profile AS
SELECT g.mentor_id, p.student_id, p.student_no, p.display_name,
       p.major, p.cohort, p.bio, p.approved_tags, p.interests,
       p.course_count, p.competition_count, p.research_count
FROM compass.privacy_grant g
JOIN compass.v_student_portrait p ON p.student_id = g.student_id
WHERE g.scope = 'profile' AND g.revoked_at IS NULL
  AND (g.expires_at IS NULL OR g.expires_at > CURRENT_TIMESTAMP);

COMMENT ON VIEW compass.v_authorized_student_profile IS '当前有效的画像摘要授权；服务端按当前导师编号查询此视图';

CREATE OR REPLACE FUNCTION compass.fn_apply_tag_review()
RETURNS trigger LANGUAGE plpgsql SET search_path = compass, pg_temp AS $$
BEGIN
    UPDATE student_tag SET review_status = NEW.decision
    WHERE student_tag_id = NEW.student_tag_id;
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_tag_review_apply
AFTER INSERT ON compass.tag_review
FOR EACH ROW EXECUTE FUNCTION compass.fn_apply_tag_review();

COMMENT ON TRIGGER trg_tag_review_apply ON compass.tag_review IS '审核历史只追加，自动同步能力标签当前状态';

CREATE OR REPLACE FUNCTION compass.fn_create_profile_snapshot(p_student_id bigint)
RETURNS bigint LANGUAGE plpgsql SET search_path = compass, pg_temp AS $$
DECLARE
    v_version integer;
    v_snapshot_id bigint;
    v_data jsonb;
BEGIN
    -- 同一学生的快照顺序生成，版本号不会在并发请求中重复。
    PERFORM 1 FROM student WHERE student_id = p_student_id FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'Student % does not exist', p_student_id USING ERRCODE = '22023';
    END IF;

    SELECT COALESCE(max(version_no), 0) + 1 INTO v_version
    FROM profile_snapshot WHERE student_id = p_student_id;

    SELECT to_jsonb(p) || jsonb_build_object(
        'catalog_size', (SELECT count(*) FROM tag),
        'axis_version', 1,
        'courses', COALESCE((
            SELECT jsonb_agg(jsonb_build_object(
                'record_id', cr.course_record_id, 'course_id', c.course_id,
                'course_name', c.course_name, 'credits', c.credits, 'term', cr.term, 'grade', cr.grade
            ) ORDER BY cr.course_record_id)
            FROM course_record cr JOIN course c ON c.course_id = cr.course_id
            WHERE cr.student_id = p_student_id
        ), '[]'::jsonb),
        'competitions', COALESCE((
            SELECT jsonb_agg(jsonb_build_object(
                'record_id', cr.competition_record_id, 'competition_id', c.competition_id,
                'competition_name', c.competition_name, 'season', c.season,
                'member_role', cr.member_role, 'award', cr.award, 'participated_on', cr.participated_on
            ) ORDER BY cr.competition_record_id)
            FROM competition_record cr JOIN competition c ON c.competition_id = cr.competition_id
            WHERE cr.student_id = p_student_id
        ), '[]'::jsonb),
        'research', COALESCE((
            SELECT jsonb_agg(jsonb_build_object(
                'record_id', rr.research_record_id, 'project_id', rp.project_id,
                'project_title', rp.project_title, 'research_direction', rp.research_direction,
                'member_role', rr.member_role, 'contribution', rr.contribution,
                'joined_on', rr.joined_on, 'left_on', rr.left_on
            ) ORDER BY rr.research_record_id)
            FROM research_record rr JOIN research_project rp ON rp.project_id = rr.project_id
            WHERE rr.student_id = p_student_id
        ), '[]'::jsonb)
    ) INTO v_data
    FROM v_student_portrait p WHERE p.student_id = p_student_id;

    INSERT INTO profile_snapshot(student_id, version_no, snapshot_data)
    VALUES (p_student_id, v_version, v_data) RETURNING snapshot_id INTO v_snapshot_id;
    RETURN v_snapshot_id;
END;
$$;

COMMENT ON FUNCTION compass.fn_create_profile_snapshot(bigint) IS '生成含审核能力、兴趣及经历事实的历史画像，返回快照编号';
COMMIT;
