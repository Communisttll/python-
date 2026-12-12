BEGIN;
SET LOCAL search_path = compass, public;

CREATE OR REPLACE FUNCTION compass.fn_score_profile(p_profile jsonb, p_policy_id bigint)
RETURNS TABLE(target_id bigint, ability_score numeric, interest_score numeric, total_score numeric, explanation_data jsonb)
LANGUAGE sql STABLE SET search_path = compass, pg_temp AS $$
WITH abilities AS (
    SELECT * FROM jsonb_to_recordset(p_profile->'approved_tags')
    AS a(tag_id bigint, level numeric, tag_name text, evidence jsonb)
), interests AS (
    SELECT * FROM jsonb_to_recordset(p_profile->'interests')
    AS i(tag_id bigint, priority numeric)
), policy AS (
    SELECT rp.policy_id, rp.version_code, rp.ability_weight, rp.interest_weight
    FROM recommendation_policy rp WHERE rp.policy_id = p_policy_id
), matches AS (
    SELECT rt.target_id, rt.target_kind, rt.headline, rt.summary, rt.deadline, p.version_code,
           p.ability_weight, p.interest_weight,
           round(100 * sum(tr.importance * least(COALESCE(a.level,0) / tr.required_level,1))
                 / sum(tr.importance), 2) AS ability_score,
           round(100 * sum(tr.importance * COALESCE(i.priority,0) / 5)
                 / sum(tr.importance), 2) AS interest_score,
           jsonb_agg(jsonb_build_object(
               'tag_id', t.tag_id, 'tag_name', t.tag_name, 'required_level', tr.required_level,
               'student_level', COALESCE(a.level,0), 'importance', tr.importance,
               'gap', greatest(tr.required_level - COALESCE(a.level,0),0),
               'interest_priority', COALESCE(i.priority,0), 'evidence', COALESCE(a.evidence,'[]'::jsonb)
           ) ORDER BY tr.importance DESC, t.tag_id) AS requirements
    FROM recommendation_target rt
    JOIN target_requirement tr ON tr.target_id = rt.target_id
    JOIN tag t ON t.tag_id = tr.tag_id
    CROSS JOIN policy p
    LEFT JOIN abilities a ON a.tag_id = tr.tag_id
    LEFT JOIN interests i ON i.tag_id = tr.tag_id
    WHERE rt.status = 'published' AND (rt.deadline IS NULL OR rt.deadline > CURRENT_TIMESTAMP)
    GROUP BY rt.target_id, rt.target_kind, rt.headline,
             p.version_code, p.ability_weight, p.interest_weight
)
SELECT m.target_id, m.ability_score, m.interest_score,
       round(m.ability_score * m.ability_weight + m.interest_score * m.interest_weight,2),
       jsonb_build_object(
           'headline', m.headline, 'target_kind', m.target_kind,
           'summary', m.summary, 'deadline', m.deadline,
           'policy_version', m.version_code, 'ability_weight', m.ability_weight,
           'interest_weight', m.interest_weight, 'requirements', m.requirements
       )
FROM matches m;
$$;

CREATE OR REPLACE FUNCTION compass.fn_generate_recommendations(p_student_id bigint, p_policy_id bigint DEFAULT NULL)
RETURNS bigint LANGUAGE plpgsql SET search_path = compass, pg_temp AS $$
DECLARE
    v_policy_id bigint;
    v_snapshot_id bigint;
    v_run_id bigint;
    v_data jsonb;
BEGIN
    SELECT policy_id INTO v_policy_id FROM recommendation_policy
    WHERE (p_policy_id IS NULL AND is_active) OR policy_id = p_policy_id;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'No applicable recommendation policy' USING ERRCODE='22023';
    END IF;
    v_snapshot_id := fn_create_profile_snapshot(p_student_id);
    SELECT snapshot_data INTO v_data FROM profile_snapshot WHERE snapshot_id = v_snapshot_id;
    INSERT INTO recommendation_run(snapshot_id,policy_id)
    VALUES (v_snapshot_id,v_policy_id) RETURNING run_id INTO v_run_id;
    INSERT INTO recommendation_item(run_id,target_id,ability_score,interest_score,total_score,explanation_data)
    SELECT v_run_id,s.target_id,s.ability_score,s.interest_score,s.total_score,s.explanation_data
    FROM fn_score_profile(v_data,v_policy_id) s;
    RETURN v_run_id;
END;
$$;

CREATE OR REPLACE VIEW compass.v_ranked_recommendations AS
SELECT ps.student_id, r.run_id, ps.version_no, ri.item_id, ri.target_id,
       ri.ability_score, ri.interest_score, ri.total_score, ri.explanation_data,
       row_number() OVER (PARTITION BY r.run_id ORDER BY ri.total_score DESC,ri.target_id) AS rank_no
FROM compass.recommendation_run r
JOIN compass.profile_snapshot ps ON ps.snapshot_id = r.snapshot_id
JOIN compass.recommendation_item ri ON ri.run_id = r.run_id;

COMMENT ON FUNCTION compass.fn_score_profile(jsonb,bigint) IS '按审核能力和兴趣计算分项得分，并返回要求、证据与差距；不修改数据';
COMMENT ON FUNCTION compass.fn_generate_recommendations(bigint,bigint) IS '生成画像快照和正式推荐批次，保存当时的分数及解释';
COMMENT ON VIEW compass.v_ranked_recommendations IS '按总分降序、目标编号升序展示稳定的历史排名';
COMMIT;
