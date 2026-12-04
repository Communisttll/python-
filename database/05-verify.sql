-- 使用 04-demo-data.sql 的演示数据验证核心业务，结束时回滚变更。
BEGIN;
SET LOCAL search_path=compass,public;
SET LOCAL TIME ZONE 'Asia/Shanghai';

DO $$
DECLARE
    v_old_snapshot_id bigint;
    v_old_data jsonb;
    v_new_run_id bigint;
    v_score numeric;
BEGIN
    SELECT snapshot_id,snapshot_data INTO v_old_snapshot_id,v_old_data
    FROM profile_snapshot WHERE student_id=1 ORDER BY version_no DESC LIMIT 1;
    SELECT total_score INTO v_score FROM v_ranked_recommendations
    WHERE student_id=1 AND target_id=201 ORDER BY run_id DESC LIMIT 1;
    IF v_score IS DISTINCT FROM 78.86 THEN RAISE EXCEPTION 'Baseline score mismatch: %',v_score; END IF;
    IF EXISTS (SELECT 1 FROM jsonb_array_elements(v_old_data->'approved_tags') a WHERE a->>'tag_id'='3') THEN
        RAISE EXCEPTION 'Pending statistics tag appeared in the approved portrait';
    END IF;
    IF EXISTS (SELECT 1 FROM v_student_portrait p, jsonb_array_elements(p.approved_tags) a
               WHERE p.student_id=4 AND a->>'tag_id'='4') THEN
        RAISE EXCEPTION 'Rejected tag appeared in the portrait';
    END IF;
    RAISE NOTICE 'PASS 1: pending/rejected tags excluded; baseline score independently checked.';

    INSERT INTO tag_review(student_tag_id,reviewer_id,decision,comment)
    VALUES(103,1,'approved','核心验证：通过统计分析证据。');
    IF (SELECT review_status FROM student_tag WHERE student_tag_id=103) <> 'approved' THEN
        RAISE EXCEPTION 'Review trigger did not update the tag';
    END IF;
    v_new_run_id := fn_generate_recommendations(1);
    SELECT total_score INTO v_score FROM recommendation_item WHERE run_id=v_new_run_id AND target_id=201;
    IF v_score IS DISTINCT FROM 84.57 THEN RAISE EXCEPTION 'Updated score mismatch: %',v_score; END IF;
    IF (SELECT snapshot_data FROM profile_snapshot WHERE snapshot_id=v_old_snapshot_id) IS DISTINCT FROM v_old_data THEN
        RAISE EXCEPTION 'Historical snapshot changed';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM profile_snapshot WHERE student_id=1 AND version_no=2) THEN
        RAISE EXCEPTION 'New snapshot version missing';
    END IF;
    RAISE NOTICE 'PASS 2: review -> portrait -> new recommendation works; score 78.86 -> 84.57; historical snapshot preserved.';

    IF NOT EXISTS (SELECT 1 FROM v_authorized_student_profile WHERE student_id=1 AND mentor_id=1) THEN
        RAISE EXCEPTION 'Active grant missing';
    END IF;
    IF EXISTS (SELECT 1 FROM v_authorized_student_profile WHERE student_id=1 AND mentor_id=2) THEN
        RAISE EXCEPTION 'A different mentor received the private profile';
    END IF;
    UPDATE privacy_grant SET revoked_at=CURRENT_TIMESTAMP
    WHERE student_id=1 AND mentor_id=1 AND scope='profile';
    IF EXISTS (SELECT 1 FROM v_authorized_student_profile WHERE student_id=1 AND mentor_id=1) THEN
        RAISE EXCEPTION 'Revoked grant remained visible';
    END IF;
    RAISE NOTICE 'PASS 3: mentor-specific grant and immediate revocation work.';

    BEGIN
        UPDATE student_tag SET level=6 WHERE student_tag_id=103;
        RAISE EXCEPTION 'Invalid ability level was accepted';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
    BEGIN
        UPDATE recommendation_target SET project_id=1 WHERE target_id=101;
        RAISE EXCEPTION 'Multiple target sources were accepted';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
    RAISE NOTICE 'PASS 4: ability range and mutually exclusive target sources enforced.';

    BEGIN
        INSERT INTO target_requirement(target_id,tag_id,required_level,importance)
        VALUES(201,999999999,3,1);
        RAISE EXCEPTION 'Orphan foreign key was accepted';
    EXCEPTION WHEN foreign_key_violation THEN NULL;
    END;
    RAISE NOTICE 'PASS 5: foreign key rejects an unknown tag.';
END;
$$;
ROLLBACK;

SELECT CURRENT_TIMESTAMP AS verified_at, current_database() AS database, version();
SELECT table_type,count(*) FROM information_schema.tables WHERE table_schema='compass' GROUP BY table_type;
SELECT contype,count(*) FROM pg_constraint WHERE connamespace='compass'::regnamespace AND contype IN ('p','f','u','c') GROUP BY contype ORDER BY contype;
SELECT indexname,indexdef FROM pg_indexes WHERE schemaname='compass' AND indexname='idx_target_status_kind_deadline';
SELECT 'CORE_DATABASE_CHECKS_PASSED' AS result;
