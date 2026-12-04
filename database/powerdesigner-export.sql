/*==============================================================*/
/* DBMS name:      PostgreSQL 9.x                               */
/* Created on:     2026/12/4 11:31:23                           */
/*==============================================================*/


drop table account;

drop table competition;

drop table competition_record;

drop table course;

drop table course_record;

drop table mentor;

drop table privacy_grant;

drop table profile_snapshot;

drop table recommendation_feedback;

drop table recommendation_item;

drop table recommendation_policy;

drop table recommendation_run;

drop index idx_target_status_kind_deadline;

drop table recommendation_target;

drop table research_project;

drop table research_record;

drop table student;

drop table student_interest;

drop table student_tag;

drop table tag;

drop table tag_category;

drop table tag_evidence;

drop table tag_review;

drop table target_requirement;

/*==============================================================*/
/* Table: account                                               */
/*==============================================================*/
create table account (
   account_id           bigint               not null,
   login_name           varchar(64)          not null,
   password_hash        varchar(255)         not null,
   display_name         varchar(80)          not null,
   role                 varchar(24)          not null,
   status               varchar(24)          not null default 'active',
   created_at           timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_account primary key (account_id),
   constraint uq_account_1 unique (login_name),
   constraint CKT_ACCOUNT check ((role IN ('student','mentor','admin')) AND (status IN ('active','disabled')))
);

comment on table account is
'统一登录身份与角色；管理员直接使用账户角色。';

/*==============================================================*/
/* Table: competition                                           */
/*==============================================================*/
create table competition (
   competition_id       bigint               not null,
   competition_name     text                 not null,
   competition_level    varchar(24)          not null,
   season               text                 not null,
   organizer            text                 not null,
   constraint pk_competition primary key (competition_id),
   constraint uq_competition_1 unique (competition_name, season)
);

comment on table competition is
'按赛季区分的竞赛目录，也是竞赛推荐的基础对象。';

/*==============================================================*/
/* Table: competition_record                                    */
/*==============================================================*/
create table competition_record (
   competition_record_id bigint               not null,
   student_id           bigint               not null,
   competition_id       bigint               not null,
   member_role          text                 not null,
   award                text                 not null,
   participated_on      date                 not null,
   constraint pk_competition_record primary key (competition_record_id),
   constraint uq_competition_record_1 unique (student_id, competition_id)
);

comment on table competition_record is
'学生在竞赛中的角色与获奖记录。';

/*==============================================================*/
/* Table: course                                                */
/*==============================================================*/
create table course (
   course_id            bigint               not null,
   course_code          varchar(32)          not null,
   course_name          text                 not null,
   credits              numeric(4,1)         not null,
   constraint pk_course primary key (course_id),
   constraint uq_course_1 unique (course_code),
   constraint CKT_COURSE check ((credits > 0))
);

comment on table course is
'课程目录，同一课程可有不同学期的学习记录。';

/*==============================================================*/
/* Table: course_record                                         */
/*==============================================================*/
create table course_record (
   course_record_id     bigint               not null,
   student_id           bigint               not null,
   course_id            bigint               not null,
   term                 varchar(24)          not null,
   grade                numeric(5,2)         not null,
   recorded_at          timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_course_record primary key (course_record_id),
   constraint uq_course_record_1 unique (student_id, course_id, term),
   constraint CKT_COURSE_RECORD check ((grade BETWEEN 0 AND 100))
);

comment on table course_record is
'学生在某学期的课程成绩事实。';

/*==============================================================*/
/* Table: mentor                                                */
/*==============================================================*/
create table mentor (
   mentor_id            bigint               not null,
   account_id           bigint               not null,
   staff_no             varchar(32)          not null,
   department           text                 not null,
   title                text                 not null,
   bio                  text                 not null,
   constraint pk_mentor primary key (mentor_id),
   constraint uq_mentor_1 unique (account_id),
   constraint uq_mentor_2 unique (staff_no)
);

comment on table mentor is
'教师或导师业务档案。';

/*==============================================================*/
/* Table: privacy_grant                                         */
/*==============================================================*/
create table privacy_grant (
   grant_id             bigint               not null,
   student_id           bigint               not null,
   mentor_id            bigint               not null,
   scope                varchar(24)          not null,
   granted_at           timestamptz          not null default CURRENT_TIMESTAMP,
   expires_at           timestamptz          null,
   revoked_at           timestamptz          null,
   constraint pk_privacy_grant primary key (grant_id),
   constraint uq_privacy_grant_1 unique (student_id, mentor_id, scope),
   constraint CKT_PRIVACY_GRANT check ((scope IN ('profile','course','competition','research')) AND (expires_at IS NULL OR expires_at > granted_at) AND (revoked_at IS NULL OR revoked_at >= granted_at))
);

comment on table privacy_grant is
'学生向指定导师开放指定资料范围，可到期或撤销。';

/*==============================================================*/
/* Table: profile_snapshot                                      */
/*==============================================================*/
create table profile_snapshot (
   snapshot_id          bigint               not null,
   student_id           bigint               not null,
   version_no           integer              not null,
   snapshot_data        jsonb                not null,
   created_at           timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_profile_snapshot primary key (snapshot_id),
   constraint uq_profile_snapshot_1 unique (student_id, version_no),
   constraint CKT_PROFILE_SNAPSHOT check ((version_no > 0))
);

comment on table profile_snapshot is
'推荐时使用的历史画像，包括审核能力、兴趣和证据摘要。';

/*==============================================================*/
/* Table: recommendation_feedback                               */
/*==============================================================*/
create table recommendation_feedback (
   feedback_id          bigint               not null,
   item_id              bigint               not null,
   action               varchar(24)          not null,
   reason               text                 null,
   occurred_at          timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_recommendation_feedback primary key (feedback_id),
   constraint CKT_RECOMMENDATION_FEEDBACK check ((action IN ('click','interested','not_interested')))
);

comment on table recommendation_feedback is
'记录每次点击和学生的推荐态度。';

/*==============================================================*/
/* Table: recommendation_item                                   */
/*==============================================================*/
create table recommendation_item (
   item_id              bigint               not null,
   run_id               bigint               not null,
   target_id            bigint               not null,
   ability_score        numeric(5,2)         not null,
   interest_score       numeric(5,2)         not null,
   total_score          numeric(5,2)         not null,
   explanation_data     jsonb                not null,
   constraint pk_recommendation_item primary key (item_id),
   constraint uq_recommendation_item_1 unique (run_id, target_id),
   constraint CKT_RECOMMENDATION_ITEM check ((ability_score BETWEEN 0 AND 100 AND interest_score BETWEEN 0 AND 100 AND total_score BETWEEN 0 AND 100))
);

comment on table recommendation_item is
'一个批次对一个目标的分项得分与当时的要求、证据和差距。';

/*==============================================================*/
/* Table: recommendation_policy                                 */
/*==============================================================*/
create table recommendation_policy (
   policy_id            bigint               not null,
   version_code         varchar(32)          not null,
   policy_name          text                 not null,
   ability_weight       numeric(3,2)         not null,
   interest_weight      numeric(3,2)         not null,
   is_active            boolean              not null default 'false',
   created_at           timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_recommendation_policy primary key (policy_id),
   constraint uq_recommendation_policy_1 unique (version_code),
   constraint CKT_RECOMMENDATION_POLICY check ((ability_weight BETWEEN 0 AND 1 AND interest_weight BETWEEN 0 AND 1 AND ability_weight + interest_weight = 1))
);

comment on table recommendation_policy is
'不可变的评分策略版本，初始为能力80%、兴趣20%。';

/*==============================================================*/
/* Table: recommendation_run                                    */
/*==============================================================*/
create table recommendation_run (
   run_id               bigint               not null,
   snapshot_id          bigint               not null,
   policy_id            bigint               not null,
   generated_at         timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_recommendation_run primary key (run_id)
);

comment on table recommendation_run is
'一次正式推荐计算，固定画像输入和策略版本。';

/*==============================================================*/
/* Table: recommendation_target                                 */
/*==============================================================*/
create table recommendation_target (
   target_id            bigint               not null,
   mentor_id            bigint               null,
   project_id           bigint               null,
   competition_id       bigint               null,
   publisher_id         bigint               not null,
   target_kind          varchar(24)          not null,
   headline             text                 not null,
   summary              text                 not null,
   status               varchar(24)          not null default 'draft',
   deadline             timestamptz          null,
   created_at           timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_recommendation_target primary key (target_id),
   constraint uq_recommendation_target_1 unique (mentor_id),
   constraint uq_recommendation_target_2 unique (project_id),
   constraint uq_recommendation_target_3 unique (competition_id),
   constraint CKT_RECOMMENDATION_TARGET check ((status IN ('draft','published','closed')) AND ((target_kind = 'mentor' AND mentor_id IS NOT NULL AND num_nonnulls(mentor_id, project_id, competition_id) = 1) OR (target_kind = 'project' AND project_id IS NOT NULL AND num_nonnulls(mentor_id, project_id, competition_id) = 1) OR (target_kind = 'competition' AND competition_id IS NOT NULL AND num_nonnulls(mentor_id, project_id, competition_id) = 1)))
);

comment on table recommendation_target is
'导师、课题、竞赛的统一推荐目录；按类型关联唯一基础对象。';

/*==============================================================*/
/* Index: idx_target_status_kind_deadline                       */
/*==============================================================*/
create  index idx_target_status_kind_deadline on recommendation_target (
status,
target_kind,
deadline
);

/*==============================================================*/
/* Table: research_project                                      */
/*==============================================================*/
create table research_project (
   project_id           bigint               not null,
   mentor_id            bigint               null,
   project_title        text                 not null,
   research_direction   text                 not null,
   summary              text                 not null,
   status               varchar(24)          not null,
   starts_on            date                 not null,
   ends_on              date                 null,
   constraint pk_research_project primary key (project_id),
   constraint CKT_RESEARCH_PROJECT check ((status IN ('planned','ongoing','completed')) AND (ends_on IS NULL OR ends_on >= starts_on))
);

comment on table research_project is
'科研课题或既往科研项目；校外经历可暂不关联系统内导师。';

/*==============================================================*/
/* Table: research_record                                       */
/*==============================================================*/
create table research_record (
   research_record_id   bigint               not null,
   student_id           bigint               not null,
   project_id           bigint               not null,
   member_role          text                 not null,
   contribution         text                 not null,
   joined_on            date                 not null,
   left_on              date                 null,
   constraint pk_research_record primary key (research_record_id),
   constraint uq_research_record_1 unique (student_id, project_id),
   constraint CKT_RESEARCH_RECORD check ((left_on IS NULL OR left_on >= joined_on))
);

comment on table research_record is
'学生参与课题的角色、贡献和时间范围。';

/*==============================================================*/
/* Table: student                                               */
/*==============================================================*/
create table student (
   student_id           bigint               not null,
   account_id           bigint               not null,
   student_no           varchar(32)          not null,
   major                text                 not null,
   cohort               smallint             not null,
   bio                  text                 null,
   constraint pk_student primary key (student_id),
   constraint uq_student_1 unique (account_id),
   constraint uq_student_2 unique (student_no)
);

comment on table student is
'学生业务档案，姓名从账户获取。';

/*==============================================================*/
/* Table: student_interest                                      */
/*==============================================================*/
create table student_interest (
   interest_id          bigint               not null,
   student_id           bigint               not null,
   tag_id               bigint               not null,
   priority             smallint             not null,
   created_at           timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_student_interest primary key (interest_id),
   constraint uq_student_interest_1 unique (student_id, tag_id),
   constraint CKT_STUDENT_INTEREST check ((priority BETWEEN 1 AND 5))
);

comment on table student_interest is
'独立于已验证能力的研究兴趣及优先级。';

/*==============================================================*/
/* Table: student_tag                                           */
/*==============================================================*/
create table student_tag (
   student_tag_id       bigint               not null,
   student_id           bigint               not null,
   tag_id               bigint               not null,
   level                smallint             not null,
   review_status        varchar(24)          not null default 'pending',
   submitted_at         timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_student_tag primary key (student_tag_id),
   constraint uq_student_tag_1 unique (student_id, tag_id),
   constraint CKT_STUDENT_TAG check ((level BETWEEN 1 AND 5) AND (review_status IN ('pending','approved','rejected')))
);

comment on table student_tag is
'学生申报的能力等级与当前审核状态。';

/*==============================================================*/
/* Table: tag                                                   */
/*==============================================================*/
create table tag (
   tag_id               bigint               not null,
   category_id          bigint               not null,
   tag_code             varchar(64)          not null,
   tag_name             varchar(80)          not null,
   description          text                 not null,
   constraint pk_tag primary key (tag_id),
   constraint uq_tag_1 unique (tag_code),
   constraint uq_tag_2 unique (category_id, tag_name)
);

comment on table tag is
'可用于能力、兴趣和机会要求的共同词汇。';

/*==============================================================*/
/* Table: tag_category                                          */
/*==============================================================*/
create table tag_category (
   category_id          bigint               not null,
   category_code        varchar(24)          not null,
   category_name        text                 not null,
   description          text                 not null,
   constraint pk_tag_category primary key (category_id),
   constraint uq_tag_category_1 unique (category_code),
   constraint CKT_TAG_CATEGORY check ((category_code IN ('course','skill','competition','research')))
);

comment on table tag_category is
'课程、技能、竞赛、科研四类可维护标签目录。';

/*==============================================================*/
/* Table: tag_evidence                                          */
/*==============================================================*/
create table tag_evidence (
   evidence_id          bigint               not null,
   student_tag_id       bigint               not null,
   course_record_id     bigint               null,
   competition_record_id bigint               null,
   research_record_id   bigint               null,
   evidence_kind        varchar(24)          not null,
   description          text                 not null,
   submitted_at         timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_tag_evidence primary key (evidence_id),
   constraint CKT_TAG_EVIDENCE check (((evidence_kind = 'self' AND num_nonnulls(course_record_id, competition_record_id, research_record_id) = 0) OR (evidence_kind = 'course' AND course_record_id IS NOT NULL AND num_nonnulls(course_record_id, competition_record_id, research_record_id) = 1) OR (evidence_kind = 'competition' AND competition_record_id IS NOT NULL AND num_nonnulls(course_record_id, competition_record_id, research_record_id) = 1) OR (evidence_kind = 'research' AND research_record_id IS NOT NULL AND num_nonnulls(course_record_id, competition_record_id, research_record_id) = 1)))
);

comment on table tag_evidence is
'能力标签的来源材料；具体经历来源至多选择一种，自述可无经历外键。';

/*==============================================================*/
/* Table: tag_review                                            */
/*==============================================================*/
create table tag_review (
   review_id            bigint               not null,
   student_tag_id       bigint               not null,
   reviewer_id          bigint               not null,
   decision             varchar(24)          not null,
   comment              text                 not null,
   reviewed_at          timestamptz          not null default CURRENT_TIMESTAMP,
   constraint pk_tag_review primary key (review_id),
   constraint CKT_TAG_REVIEW check ((decision IN ('approved','rejected')))
);

comment on table tag_review is
'追加保存管理员对标签证据的审核结论。';

/*==============================================================*/
/* Table: target_requirement                                    */
/*==============================================================*/
create table target_requirement (
   requirement_id       bigint               not null,
   target_id            bigint               not null,
   tag_id               bigint               not null,
   required_level       smallint             not null,
   importance           smallint             not null,
   constraint pk_target_requirement primary key (requirement_id),
   constraint uq_target_requirement_1 unique (target_id, tag_id),
   constraint CKT_TARGET_REQUIREMENT check ((required_level BETWEEN 1 AND 5) AND (importance BETWEEN 1 AND 5))
);

comment on table target_requirement is
'推荐对象对标签的等级要求和重要性。';

alter table competition_record
   add constraint FK_COMPETIT_R05_STUDENT foreign key (student_id)
      references student (student_id)
      on delete restrict on update restrict;

alter table competition_record
   add constraint FK_COMPETIT_R06_COMPETIT foreign key (competition_id)
      references competition (competition_id)
      on delete restrict on update restrict;

alter table course_record
   add constraint FK_COURSE_R_R03_STUDENT foreign key (student_id)
      references student (student_id)
      on delete restrict on update restrict;

alter table course_record
   add constraint FK_COURSE_R_R04_COURSE foreign key (course_id)
      references course (course_id)
      on delete restrict on update restrict;

alter table mentor
   add constraint FK_MENTOR_R02_ACCOUNT foreign key (account_id)
      references account (account_id)
      on delete restrict on update restrict;

alter table privacy_grant
   add constraint FK_PRIVACY__R33_STUDENT foreign key (student_id)
      references student (student_id)
      on delete restrict on update restrict;

alter table privacy_grant
   add constraint FK_PRIVACY__R34_MENTOR foreign key (mentor_id)
      references mentor (mentor_id)
      on delete restrict on update restrict;

alter table profile_snapshot
   add constraint FK_PROFILE__R27_STUDENT foreign key (student_id)
      references student (student_id)
      on delete restrict on update restrict;

alter table recommendation_feedback
   add constraint FK_RECOMMEN_R32_RECOMMEN foreign key (item_id)
      references recommendation_item (item_id)
      on delete restrict on update restrict;

alter table recommendation_item
   add constraint FK_RECOMMEN_R30_RECOMMEN foreign key (run_id)
      references recommendation_run (run_id)
      on delete restrict on update restrict;

alter table recommendation_item
   add constraint FK_RECOMMEN_R31_RECOMMEN foreign key (target_id)
      references recommendation_target (target_id)
      on delete restrict on update restrict;

alter table recommendation_run
   add constraint FK_RECOMMEN_R28_PROFILE_ foreign key (snapshot_id)
      references profile_snapshot (snapshot_id)
      on delete restrict on update restrict;

alter table recommendation_run
   add constraint FK_RECOMMEN_R29_RECOMMEN foreign key (policy_id)
      references recommendation_policy (policy_id)
      on delete restrict on update restrict;

alter table recommendation_target
   add constraint FK_RECOMMEN_R19_MENTOR foreign key (mentor_id)
      references mentor (mentor_id)
      on delete restrict on update restrict;

alter table recommendation_target
   add constraint FK_RECOMMEN_R20_RESEARCH foreign key (project_id)
      references research_project (project_id)
      on delete restrict on update restrict;

alter table recommendation_target
   add constraint FK_RECOMMEN_R21_COMPETIT foreign key (competition_id)
      references competition (competition_id)
      on delete restrict on update restrict;

alter table recommendation_target
   add constraint FK_RECOMMEN_R22_ACCOUNT foreign key (publisher_id)
      references account (account_id)
      on delete restrict on update restrict;

alter table research_project
   add constraint FK_RESEARCH_R07_MENTOR foreign key (mentor_id)
      references mentor (mentor_id)
      on delete restrict on update restrict;

alter table research_record
   add constraint FK_RESEARCH_R08_STUDENT foreign key (student_id)
      references student (student_id)
      on delete restrict on update restrict;

alter table research_record
   add constraint FK_RESEARCH_R09_RESEARCH foreign key (project_id)
      references research_project (project_id)
      on delete restrict on update restrict;

alter table student
   add constraint FK_STUDENT_R01_ACCOUNT foreign key (account_id)
      references account (account_id)
      on delete restrict on update restrict;

alter table student_interest
   add constraint FK_STUDENT__R25_STUDENT foreign key (student_id)
      references student (student_id)
      on delete restrict on update restrict;

alter table student_interest
   add constraint FK_STUDENT__R26_TAG foreign key (tag_id)
      references tag (tag_id)
      on delete restrict on update restrict;

alter table student_tag
   add constraint FK_STUDENT__R11_STUDENT foreign key (student_id)
      references student (student_id)
      on delete restrict on update restrict;

alter table student_tag
   add constraint FK_STUDENT__R12_TAG foreign key (tag_id)
      references tag (tag_id)
      on delete restrict on update restrict;

alter table tag
   add constraint FK_TAG_R10_TAG_CATE foreign key (category_id)
      references tag_category (category_id)
      on delete restrict on update restrict;

alter table tag_evidence
   add constraint FK_TAG_EVID_R13_STUDENT_ foreign key (student_tag_id)
      references student_tag (student_tag_id)
      on delete restrict on update restrict;

alter table tag_evidence
   add constraint FK_TAG_EVID_R14_COURSE_R foreign key (course_record_id)
      references course_record (course_record_id)
      on delete restrict on update restrict;

alter table tag_evidence
   add constraint FK_TAG_EVID_R15_COMPETIT foreign key (competition_record_id)
      references competition_record (competition_record_id)
      on delete restrict on update restrict;

alter table tag_evidence
   add constraint FK_TAG_EVID_R16_RESEARCH foreign key (research_record_id)
      references research_record (research_record_id)
      on delete restrict on update restrict;

alter table tag_review
   add constraint FK_TAG_REVI_R17_STUDENT_ foreign key (student_tag_id)
      references student_tag (student_tag_id)
      on delete restrict on update restrict;

alter table tag_review
   add constraint FK_TAG_REVI_R18_ACCOUNT foreign key (reviewer_id)
      references account (account_id)
      on delete restrict on update restrict;

alter table target_requirement
   add constraint FK_TARGET_R_R23_RECOMMEN foreign key (target_id)
      references recommendation_target (target_id)
      on delete restrict on update restrict;

alter table target_requirement
   add constraint FK_TARGET_R_R24_TAG foreign key (tag_id)
      references tag (tag_id)
      on delete restrict on update restrict;

