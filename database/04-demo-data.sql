-- 全部人物、课程项目和机会为课程演示构造数据。
-- 演示应用账户统一密码：Compass2026!；仅用于本地课程演示。
BEGIN;
SET LOCAL search_path=compass,public;
SET LOCAL TIME ZONE 'Asia/Shanghai';

INSERT INTO compass.account (account_id, login_name, password_hash, display_name, role) VALUES
(1, 'admin', 'pbkdf2_sha256$300000$67e36195c982e2ab261bb24f37f3b949$76a4a0770f7ca544bd2c8e5edaead83ba0f032d0310025a6ae54d5779685efad', '学业中心管理员', 'admin'),
(11, 'student_lin', 'pbkdf2_sha256$300000$aa0aa3bb96e347cc04c63457509e0a53$56c22c1f9fcb42b48fdeda974fa7f094254bccd6ae6f512f465d02b45f85fd81', '林予安', 'student'),
(12, 'student_chen', 'pbkdf2_sha256$300000$8ee570c268c16beac2eb92624dac16fa$7c4726e899fb1eeb509196d32e5fff91b9250462d8264d0d0bc1277a20e27ffb', '陈知行', 'student'),
(13, 'student_zhou', 'pbkdf2_sha256$300000$f057c36c92a9ec40eabde846dd95b90a$eb5d2bb110a397215dc88c33398da69c0a4a7b0e83651929fb74d8045901ae5b', '周亦宁', 'student'),
(14, 'student_xu', 'pbkdf2_sha256$300000$25c6997f05c5ba82b848abc644a7348c$1e0012463c242a57e2c1704b50adb44e2005b2b812b1fb36e78633fd92e2a079', '许星河', 'student'),
(15, 'student_su', 'pbkdf2_sha256$300000$a7a8921fc2cfee449ddb8c6b4fc3eb75$3d1a15d8bd5003e6823bda5c6724f335ec1d83dac11200b84821293b704c38b6', '苏沐', 'student'),
(21, 'mentor_zhang', 'pbkdf2_sha256$300000$f603e18ebefaf86e75b3fd518bc4b19c$6fd295d8fa2400637b36706fa0a7e7c2d4997dfd77343d3963d3399ddf64ec38', '张老师', 'mentor'),
(22, 'mentor_du', 'pbkdf2_sha256$300000$381d84234a5da051b6e2a2143ad8e2f8$5154cc9c7795057e4c3a3eee54df781cc2ae3fca0b302e28875ce31a18461a3c', '杜老师', 'mentor'),
(23, 'mentor_gu', 'pbkdf2_sha256$300000$2dadf9aa780be305ddbc9e1354d9abf1$052cbea8a6eeb7b41683dd9b3f33ce39edaae532b7b34fdeead585d1ee7d31a4', '顾老师', 'mentor');

INSERT INTO compass.student (student_id, account_id, student_no, major, cohort, bio) VALUES
(1, 11, 'DEMO2024001', '计算机科学与技术', 2024, '希望从课程项目走向数据工程科研。'),
(2, 12, 'DEMO2024002', '计算机科学与技术', 2024, '关注可解释机器学习与数据分析。'),
(3, 13, 'DEMO2024003', '计算机科学与技术', 2024, '希望将嵌入式技能用于边缘计算。'),
(4, 14, 'DEMO2024004', '计算机科学与技术', 2024, '关注系统实验与可靠软件。'),
(5, 15, 'DEMO2024005', '计算机科学与技术', 2024, '希望把数学建模经验用于科研。');

INSERT INTO compass.mentor (mentor_id, account_id, staff_no, department, title, bio) VALUES
(1, 21, 'M001', '计算机学院', '副教授', '数据管理、校园数据与工程实践。'),
(2, 22, 'M002', '计算机学院', '教授', '可解释学习与统计建模。'),
(3, 23, 'M003', '电子与计算机学院', '副教授', '嵌入式系统与边缘计算。');

INSERT INTO compass.course (course_id, course_code, course_name, credits) VALUES
(1, 'CS-DB', '数据库系统', 3),
(2, 'CS-ALG', '算法与程序设计', 3),
(3, 'MA-STAT', '概率统计', 3),
(4, 'EE-EMB', '嵌入式系统', 3);

INSERT INTO compass.course_record (course_record_id, student_id, course_id, grade, term) VALUES
(11, 1, 1, 92, '2026秋'),
(12, 1, 2, 88, '2026秋'),
(21, 2, 2, 94, '2026秋'),
(23, 2, 3, 91, '2026秋'),
(31, 3, 1, 82, '2026秋'),
(34, 3, 4, 95, '2026秋'),
(42, 4, 2, 86, '2026秋'),
(44, 4, 4, 87, '2026秋'),
(51, 5, 1, 89, '2026秋'),
(53, 5, 3, 96, '2026秋');

INSERT INTO compass.competition (competition_id, competition_name, competition_level, season, organizer) VALUES
(1, '数学建模实践赛', '校级', '2026', '课程演示组'),
(2, '数据应用创新赛', '校级', '2026', '课程演示组'),
(3, '嵌入式创新挑战', '校级', '2026', '课程演示组');

INSERT INTO compass.competition_record (competition_record_id, student_id, competition_id, member_role, award, participated_on) VALUES
(11, 1, 1, '程序实现', '二等奖', '2026-10-10'),
(22, 2, 2, '算法实现', '优秀奖', '2026-10-18'),
(51, 5, 1, '建模与论文', '一等奖', '2026-10-10');

INSERT INTO compass.research_project (project_id, mentor_id, project_title, research_direction, summary, status, starts_on) VALUES
(1, 1, '校园科研机会数据平台', '数据工程', '设计可追溯的数据模型与推荐过程。', 'ongoing', '2026-09-01'),
(2, 2, '可解释学习与特征分析', '机器学习', '分析特征与预测结果的关系。', 'ongoing', '2026-09-01'),
(3, 3, '边缘设备性能实验', '嵌入式系统', '记录设备实验并比较性能。', 'ongoing', '2026-09-01');

INSERT INTO compass.research_record (research_record_id, student_id, project_id, member_role, contribution, joined_on) VALUES
(1, 1, 1, '数据建模', '完成课程项目的数据清洗和数据库设计。', '2026-09-10'),
(2, 2, 2, '算法实验', '复现实验与整理指标。', '2026-09-12'),
(3, 3, 3, '设备实验', '完成设备采样与性能记录。', '2026-09-15'),
(4, 4, 3, '实验协作', '整理实验过程与系统日志。', '2026-09-16'),
(5, 5, 1, '统计分析', '整理数据描述统计和建模材料。', '2026-09-20');

INSERT INTO compass.tag_category (category_id, category_code, category_name, description) VALUES
(1, 'course', '课程', '课程学习相关能力。'),
(2, 'skill', '技能', '实践技能及工具能力。'),
(3, 'competition', '竞赛', '竞赛协作与建模能力。'),
(4, 'research', '科研', '科研阅读、实验与写作能力。');

INSERT INTO compass.tag (tag_id, category_id, tag_code, tag_name, description) VALUES
(1, 1, 'sql', '数据库与 SQL', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(2, 2, 'python', 'Python 数据处理', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(3, 2, 'statistics', '统计分析', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(4, 2, 'ml', '机器学习', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(5, 2, 'embedded', '嵌入式开发', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(6, 2, 'cpp', 'C/C++ 编程', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(7, 2, 'visualization', '数据可视化', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(8, 3, 'teamwork', '团队协作', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(9, 3, 'modeling', '数学建模', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(10, 4, 'reading', '文献阅读', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(11, 4, 'experiments', '实验设计与复现', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。'),
(12, 4, 'writing', '科研写作', '1 入门；2 基础；3 可独立完成常规任务；4 熟练应用；5 能指导与改进。');

INSERT INTO compass.student_tag (student_tag_id, student_id, tag_id, level) VALUES
(101, 1, 1, 4),
(102, 1, 2, 4),
(103, 1, 3, 1),
(110, 1, 10, 3),
(111, 1, 11, 3),
(112, 1, 12, 2),
(202, 2, 2, 4),
(203, 2, 3, 3),
(204, 2, 4, 4),
(207, 2, 7, 3),
(210, 2, 10, 4),
(212, 2, 12, 3),
(301, 3, 1, 2),
(305, 3, 5, 4),
(306, 3, 6, 4),
(308, 3, 8, 3),
(310, 3, 10, 3),
(311, 3, 11, 4),
(402, 4, 2, 2),
(404, 4, 4, 1),
(405, 4, 5, 3),
(406, 4, 6, 3),
(408, 4, 8, 2),
(411, 4, 11, 3),
(501, 5, 1, 3),
(502, 5, 2, 3),
(503, 5, 3, 4),
(508, 5, 8, 4),
(509, 5, 9, 4),
(512, 5, 12, 2);

INSERT INTO compass.tag_evidence (evidence_id, student_tag_id, evidence_kind, description, course_record_id, competition_record_id, research_record_id) VALUES
(101, 101, 'course', '以本学期课程学习与项目实践为依据（演示材料）。', 11, NULL, NULL),
(102, 102, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(103, 103, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(110, 110, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 1),
(111, 111, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 1),
(112, 112, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 1),
(202, 202, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(203, 203, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(204, 204, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(207, 207, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(210, 210, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 2),
(212, 212, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 2),
(301, 301, 'course', '以本学期课程学习与项目实践为依据（演示材料）。', 31, NULL, NULL),
(305, 305, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(306, 306, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(308, 308, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(310, 310, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 3),
(311, 311, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 3),
(402, 402, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(404, 404, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(405, 405, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(406, 406, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(408, 408, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(411, 411, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 4),
(501, 501, 'course', '以本学期课程学习与项目实践为依据（演示材料）。', 51, NULL, NULL),
(502, 502, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(503, 503, 'self', '课程项目实践与技能自述，供审核核对（演示材料）。', NULL, NULL, NULL),
(508, 508, 'competition', '以参赛分工与成果说明为依据（演示材料）。', NULL, 51, NULL),
(509, 509, 'competition', '以参赛分工与成果说明为依据（演示材料）。', NULL, 51, NULL),
(512, 512, 'research', '以课题参与记录和具体贡献为依据（演示材料）。', NULL, NULL, 5);

INSERT INTO compass.tag_review (review_id, student_tag_id, reviewer_id, decision, comment) VALUES
(1, 101, 1, 'approved', '演示材料与申报等级相符。'),
(2, 102, 1, 'approved', '演示材料与申报等级相符。'),
(3, 110, 1, 'approved', '演示材料与申报等级相符。'),
(4, 111, 1, 'approved', '演示材料与申报等级相符。'),
(5, 112, 1, 'approved', '演示材料与申报等级相符。'),
(6, 202, 1, 'approved', '演示材料与申报等级相符。'),
(7, 203, 1, 'approved', '演示材料与申报等级相符。'),
(8, 204, 1, 'approved', '演示材料与申报等级相符。'),
(9, 207, 1, 'approved', '演示材料与申报等级相符。'),
(10, 210, 1, 'approved', '演示材料与申报等级相符。'),
(11, 212, 1, 'approved', '演示材料与申报等级相符。'),
(12, 301, 1, 'approved', '演示材料与申报等级相符。'),
(13, 305, 1, 'approved', '演示材料与申报等级相符。'),
(14, 306, 1, 'approved', '演示材料与申报等级相符。'),
(15, 308, 1, 'approved', '演示材料与申报等级相符。'),
(16, 310, 1, 'approved', '演示材料与申报等级相符。'),
(17, 311, 1, 'approved', '演示材料与申报等级相符。'),
(18, 402, 1, 'approved', '演示材料与申报等级相符。'),
(19, 404, 1, 'rejected', '请补充可复现实验记录。'),
(20, 405, 1, 'approved', '演示材料与申报等级相符。'),
(21, 406, 1, 'approved', '演示材料与申报等级相符。'),
(22, 408, 1, 'approved', '演示材料与申报等级相符。'),
(23, 411, 1, 'approved', '演示材料与申报等级相符。'),
(24, 501, 1, 'approved', '演示材料与申报等级相符。'),
(25, 502, 1, 'approved', '演示材料与申报等级相符。'),
(26, 503, 1, 'approved', '演示材料与申报等级相符。'),
(27, 508, 1, 'approved', '演示材料与申报等级相符。'),
(28, 509, 1, 'approved', '演示材料与申报等级相符。'),
(29, 512, 1, 'approved', '演示材料与申报等级相符。');

INSERT INTO compass.student_interest (student_id, tag_id, priority) VALUES
(1, 1, 5),
(1, 2, 4),
(1, 3, 5),
(2, 4, 5),
(2, 3, 5),
(2, 10, 4),
(3, 5, 5),
(3, 6, 4),
(3, 11, 5),
(4, 6, 5),
(4, 5, 4),
(4, 11, 3),
(5, 9, 5),
(5, 3, 5),
(5, 12, 4);

INSERT INTO compass.recommendation_target (target_id, target_kind, headline, summary, mentor_id, project_id, competition_id, publisher_id, status) VALUES
(101, 'mentor', '张老师：数据工程方向招募', '围绕数据建模与工程实践参与课题。', 1, NULL, NULL, 21, 'published'),
(102, 'mentor', '杜老师：机器学习方向招募', '关注统计基础、机器学习与文献阅读。', 2, NULL, NULL, 22, 'published'),
(103, 'mentor', '顾老师：边缘计算方向招募', '关注嵌入式开发与实验能力。', 3, NULL, NULL, 23, 'published'),
(201, 'project', '校园科研机会数据平台', '以数据库为基础，构建可解释推荐。', NULL, 1, NULL, 21, 'published'),
(202, 'project', '可解释学习与特征分析', '开展可复现的特征分析实验。', NULL, 2, NULL, 22, 'published'),
(203, 'project', '边缘设备性能实验', '建立设备性能数据与对比实验。', NULL, 3, NULL, 23, 'published'),
(301, 'competition', '数学建模实践赛：队伍招募', '需要统计分析、建模与协作能力。', NULL, NULL, 1, 1, 'published'),
(302, 'competition', '数据应用创新赛：项目招募', '围绕数据应用完成创新作品。', NULL, NULL, 2, 1, 'published'),
(303, 'competition', '嵌入式创新挑战：项目招募', '结合软硬件设计与实验验证。', NULL, NULL, 3, 1, 'published');

INSERT INTO compass.target_requirement (target_id, tag_id, required_level, importance) VALUES
(101, 1, 3, 5),
(101, 2, 3, 4),
(101, 10, 3, 3),
(101, 12, 2, 2),
(102, 4, 3, 5),
(102, 3, 3, 4),
(102, 10, 3, 3),
(102, 12, 3, 2),
(103, 5, 3, 5),
(103, 6, 3, 4),
(103, 11, 3, 3),
(103, 8, 2, 2),
(201, 1, 4, 5),
(201, 2, 3, 4),
(201, 3, 3, 3),
(201, 12, 2, 2),
(202, 4, 4, 5),
(202, 3, 3, 4),
(202, 7, 3, 3),
(202, 10, 3, 2),
(203, 5, 4, 5),
(203, 6, 3, 4),
(203, 11, 4, 3),
(203, 10, 2, 2),
(301, 3, 3, 5),
(301, 9, 3, 4),
(301, 8, 3, 3),
(301, 2, 2, 2),
(302, 1, 3, 5),
(302, 2, 3, 4),
(302, 7, 3, 3),
(302, 8, 3, 2),
(303, 5, 3, 5),
(303, 6, 3, 4),
(303, 11, 3, 3),
(303, 8, 3, 2);

INSERT INTO compass.recommendation_policy (policy_id, version_code, policy_name, ability_weight, interest_weight, is_active) VALUES
(1, '2026.12-v1', '能力与兴趣基础策略', 0.8, 0.2, true);

INSERT INTO compass.privacy_grant (student_id, mentor_id, scope) VALUES
(1, 1, 'profile'),
(1, 1, 'course'),
(2, 2, 'profile'),
(3, 3, 'research');

SELECT compass.fn_generate_recommendations(student_id) FROM compass.student ORDER BY student_id;
INSERT INTO compass.recommendation_feedback(item_id,action) SELECT item_id,'click' FROM compass.v_ranked_recommendations WHERE student_id=1 AND rank_no=1;
INSERT INTO compass.recommendation_feedback(item_id,action,reason) SELECT item_id,'interested','符合数据工程兴趣方向。' FROM compass.v_ranked_recommendations WHERE student_id=1 AND rank_no=1;
INSERT INTO compass.recommendation_feedback(item_id,action,reason) SELECT item_id,'not_interested','希望优先考虑其他方向。' FROM compass.v_ranked_recommendations WHERE student_id=2 AND rank_no=2;

-- 显式演示编号插入完成后，将序列推进到当前最大值，便于后续界面新增。
SELECT setval(pg_get_serial_sequence('compass.account','account_id'),COALESCE(max(account_id),1),max(account_id) IS NOT NULL) FROM compass.account;
SELECT setval(pg_get_serial_sequence('compass.student','student_id'),COALESCE(max(student_id),1),max(student_id) IS NOT NULL) FROM compass.student;
SELECT setval(pg_get_serial_sequence('compass.mentor','mentor_id'),COALESCE(max(mentor_id),1),max(mentor_id) IS NOT NULL) FROM compass.mentor;
SELECT setval(pg_get_serial_sequence('compass.course','course_id'),COALESCE(max(course_id),1),max(course_id) IS NOT NULL) FROM compass.course;
SELECT setval(pg_get_serial_sequence('compass.course_record','course_record_id'),COALESCE(max(course_record_id),1),max(course_record_id) IS NOT NULL) FROM compass.course_record;
SELECT setval(pg_get_serial_sequence('compass.competition','competition_id'),COALESCE(max(competition_id),1),max(competition_id) IS NOT NULL) FROM compass.competition;
SELECT setval(pg_get_serial_sequence('compass.competition_record','competition_record_id'),COALESCE(max(competition_record_id),1),max(competition_record_id) IS NOT NULL) FROM compass.competition_record;
SELECT setval(pg_get_serial_sequence('compass.research_project','project_id'),COALESCE(max(project_id),1),max(project_id) IS NOT NULL) FROM compass.research_project;
SELECT setval(pg_get_serial_sequence('compass.research_record','research_record_id'),COALESCE(max(research_record_id),1),max(research_record_id) IS NOT NULL) FROM compass.research_record;
SELECT setval(pg_get_serial_sequence('compass.tag_category','category_id'),COALESCE(max(category_id),1),max(category_id) IS NOT NULL) FROM compass.tag_category;
SELECT setval(pg_get_serial_sequence('compass.tag','tag_id'),COALESCE(max(tag_id),1),max(tag_id) IS NOT NULL) FROM compass.tag;
SELECT setval(pg_get_serial_sequence('compass.student_tag','student_tag_id'),COALESCE(max(student_tag_id),1),max(student_tag_id) IS NOT NULL) FROM compass.student_tag;
SELECT setval(pg_get_serial_sequence('compass.tag_evidence','evidence_id'),COALESCE(max(evidence_id),1),max(evidence_id) IS NOT NULL) FROM compass.tag_evidence;
SELECT setval(pg_get_serial_sequence('compass.tag_review','review_id'),COALESCE(max(review_id),1),max(review_id) IS NOT NULL) FROM compass.tag_review;
SELECT setval(pg_get_serial_sequence('compass.student_interest','interest_id'),COALESCE(max(interest_id),1),max(interest_id) IS NOT NULL) FROM compass.student_interest;
SELECT setval(pg_get_serial_sequence('compass.recommendation_target','target_id'),COALESCE(max(target_id),1),max(target_id) IS NOT NULL) FROM compass.recommendation_target;
SELECT setval(pg_get_serial_sequence('compass.target_requirement','requirement_id'),COALESCE(max(requirement_id),1),max(requirement_id) IS NOT NULL) FROM compass.target_requirement;
SELECT setval(pg_get_serial_sequence('compass.recommendation_policy','policy_id'),COALESCE(max(policy_id),1),max(policy_id) IS NOT NULL) FROM compass.recommendation_policy;
SELECT setval(pg_get_serial_sequence('compass.profile_snapshot','snapshot_id'),COALESCE(max(snapshot_id),1),max(snapshot_id) IS NOT NULL) FROM compass.profile_snapshot;
SELECT setval(pg_get_serial_sequence('compass.recommendation_run','run_id'),COALESCE(max(run_id),1),max(run_id) IS NOT NULL) FROM compass.recommendation_run;
SELECT setval(pg_get_serial_sequence('compass.recommendation_item','item_id'),COALESCE(max(item_id),1),max(item_id) IS NOT NULL) FROM compass.recommendation_item;
SELECT setval(pg_get_serial_sequence('compass.recommendation_feedback','feedback_id'),COALESCE(max(feedback_id),1),max(feedback_id) IS NOT NULL) FROM compass.recommendation_feedback;
SELECT setval(pg_get_serial_sequence('compass.privacy_grant','grant_id'),COALESCE(max(grant_id),1),max(grant_id) IS NOT NULL) FROM compass.privacy_grant;
COMMIT;
