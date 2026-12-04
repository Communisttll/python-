# PostgreSQL 逻辑与物理设计

本设计把 23 个概念实体转换为 23 张关系表，迁移 34 条外键关系。数据库使用 PostgreSQL 18，管理工具使用 pgAdmin 4。
原始业务模型及类型、候选键、业务约束统一维护在 `models/conceptual-model.json`。

## 关系模式与规范化

基础关系的属性均为单值。学生、课程、竞赛、课题、标签等主数据单独保存，学习成绩、参赛角色和科研贡献放在相应关联记录中。
各非键属性依赖本关系的主键或非空候选键；姓名、标签分类名称和目标要求不在业务记录中反复复制，避免部分依赖和传递依赖。

学生能力与学生兴趣分别保存，因为能力等级需要证据与审核，而兴趣表示学生主动选择的方向。审核记录独立保存；能力表中的当前审核状态由审核触发器同步，用于实时查询。

快照 JSONB 和推荐解释 JSONB 是有意保存的历史投影，不作为规范化事实表的替代品。它们保留评分发生时的画像、要求与证据，防止历史推荐随当前资料变化。

## 物理实现约定

- 标识符采用 bigint identity，关联列采用 bigint。
- 分数、权重采用 numeric，避免以浮点数表示评分权重。
- 时间点采用 timestamptz，展示使用 Asia/Shanghai；日期采用 date。
- 画像和评分明细采用 JSONB；核心业务关系保留显式外键。
- 候选键使用 UNIQUE，必填属性使用 NOT NULL，等级、权重、状态与互斥来源使用 CHECK。
- 历史关联采用默认外键删除约束，关闭机会和停用账户通过业务状态表达。
- 同一推荐对象的导师、课题、竞赛来源恰好选择一个；证据可为自述或单一具体经历来源。

## 关系模式总表

| 关系 | 主键 | 其他唯一性约束（含候选键） | 外键数量 |
| --- | --- | --- | --- |
| 账户 `account` | `account_id` | (login_name) | 0 |
| 学生 `student` | `student_id` | (account_id)；(student_no) | 1 |
| 导师 `mentor` | `mentor_id` | (account_id)；(staff_no) | 1 |
| 课程 `course` | `course_id` | (course_code) | 0 |
| 课程记录 `course_record` | `course_record_id` | (student_id, course_id, term) | 2 |
| 竞赛 `competition` | `competition_id` | (competition_name, season) | 0 |
| 竞赛记录 `competition_record` | `competition_record_id` | (student_id, competition_id) | 2 |
| 科研课题 `research_project` | `project_id` | 无 | 1 |
| 科研参与记录 `research_record` | `research_record_id` | (student_id, project_id) | 2 |
| 标签分类 `tag_category` | `category_id` | (category_code) | 0 |
| 标签 `tag` | `tag_id` | (tag_code)；(category_id, tag_name) | 1 |
| 学生能力标签 `student_tag` | `student_tag_id` | (student_id, tag_id) | 2 |
| 标签证据 `tag_evidence` | `evidence_id` | 无 | 4 |
| 标签审核 `tag_review` | `review_id` | 无 | 2 |
| 学生兴趣 `student_interest` | `interest_id` | (student_id, tag_id) | 2 |
| 推荐对象 `recommendation_target` | `target_id` | (mentor_id)；(project_id)；(competition_id) | 4 |
| 对象标签要求 `target_requirement` | `requirement_id` | (target_id, tag_id) | 2 |
| 推荐策略 `recommendation_policy` | `policy_id` | (version_code) | 0 |
| 画像快照 `profile_snapshot` | `snapshot_id` | (student_id, version_no) | 1 |
| 推荐批次 `recommendation_run` | `run_id` | 无 | 2 |
| 推荐结果 `recommendation_item` | `item_id` | (run_id, target_id) | 2 |
| 推荐反馈 `recommendation_feedback` | `feedback_id` | 无 | 1 |
| 隐私授权 `privacy_grant` | `grant_id` | (student_id, mentor_id, scope) | 2 |

推荐对象的三个可空来源列设置 UNIQUE，表达每个基础对象至多进入目录一次。这类允许 NULL 的唯一性约束不作为严格的非空候选键。

## 数据库对象安排

普通索引 `idx_target_status_kind_deadline` 的三列均不是主键或外键，用于筛选已发布、指定类型且尚未截止的推荐目标。
部分唯一索引 `uq_one_active_policy` 保证同时只有一个启用策略，旧策略版本继续关联历史推荐。

`02-objects.sql` 实现画像视图、标签审核触发器和画像快照函数；`03-recommendation.sql` 实现评分、正式推荐批次和历史排名。执行结果见 `database/validation.txt`。

## PowerDesigner 原生模型

已保存原生 CDM、自动转换的 LDM、按关系模式细化的 PDM，以及 PowerDesigner 导出脚本。三个模型检查均无错误。PDM 保留 25 条提示：22 条索引存在性提示，以及推荐对象三个可空唯一来源列的必填性提示。

PostgreSQL 会为主键和唯一约束建立索引，实际对象已在数据库中核对。三个来源列允许为空，由按类型恰选一项的 CHECK 约束保证完整性。

已安装的 PowerDesigner 使用 PostgreSQL 9.x 资源文件提供绘图和原生导出约定。PG 18 的 bigint identity 在实际部署脚本 `01-schema.sql` 中表达，原生 PDM 保留 bigint；部署入口以已执行验证的 `01-schema.sql` 为准。

## 物理字段字典

### 账户 account

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `account_id` | 唯一标识 | bigint | 否 | identity |  |
| `login_name` | 登录名 | varchar(64) | 否 |  |  |
| `password_hash` | 密码散列 | varchar(255) | 否 |  |  |
| `display_name` | 显示姓名 | varchar(80) | 否 |  |  |
| `role` | 用户角色 | varchar(24) | 否 |  |  |
| `status` | 账户状态 | varchar(24) | 否 | 'active' |  |
| `created_at` | 创建时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |

### 学生 student

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `student_id` | 唯一标识 | bigint | 否 | identity |  |
| `student_no` | 学号 | varchar(32) | 否 |  |  |
| `major` | 专业 | text | 否 |  |  |
| `cohort` | 入学年级 | smallint | 否 |  |  |
| `bio` | 自我介绍 | text | 是 |  |  |
| `account_id` | 对应学生档案 | bigint | 否 |  | account.account_id |

### 导师 mentor

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `mentor_id` | 唯一标识 | bigint | 否 | identity |  |
| `staff_no` | 教师编号 | varchar(32) | 否 |  |  |
| `department` | 院系或单位 | text | 否 |  |  |
| `title` | 职称 | text | 否 |  |  |
| `bio` | 研究方向介绍 | text | 否 |  |  |
| `account_id` | 对应导师档案 | bigint | 否 |  | account.account_id |

### 课程 course

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `course_id` | 唯一标识 | bigint | 否 | identity |  |
| `course_code` | 课程代码 | varchar(32) | 否 |  |  |
| `course_name` | 课程名称 | text | 否 |  |  |
| `credits` | 学分 | numeric(4,1) | 否 |  |  |

### 课程记录 course_record

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `course_record_id` | 唯一标识 | bigint | 否 | identity |  |
| `term` | 学期 | varchar(24) | 否 |  |  |
| `grade` | 成绩 | numeric(5,2) | 否 |  |  |
| `recorded_at` | 录入时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `student_id` | 拥有课程记录 | bigint | 否 |  | student.student_id |
| `course_id` | 对应课程 | bigint | 否 |  | course.course_id |

### 竞赛 competition

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `competition_id` | 唯一标识 | bigint | 否 | identity |  |
| `competition_name` | 竞赛名称 | text | 否 |  |  |
| `competition_level` | 竞赛级别 | varchar(24) | 否 |  |  |
| `season` | 赛季 | text | 否 |  |  |
| `organizer` | 主办方 | text | 否 |  |  |

### 竞赛记录 competition_record

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `competition_record_id` | 唯一标识 | bigint | 否 | identity |  |
| `member_role` | 参赛角色 | text | 否 |  |  |
| `award` | 奖项或参与情况 | text | 否 |  |  |
| `participated_on` | 参与日期 | date | 否 |  |  |
| `student_id` | 拥有参赛记录 | bigint | 否 |  | student.student_id |
| `competition_id` | 对应竞赛 | bigint | 否 |  | competition.competition_id |

### 科研课题 research_project

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `project_id` | 唯一标识 | bigint | 否 | identity |  |
| `project_title` | 课题名称 | text | 否 |  |  |
| `research_direction` | 研究方向 | text | 否 |  |  |
| `summary` | 课题简介 | text | 否 |  |  |
| `status` | 课题状态 | varchar(24) | 否 |  |  |
| `starts_on` | 开始日期 | date | 否 |  |  |
| `ends_on` | 结束日期 | date | 是 |  |  |
| `mentor_id` | 指导课题 | bigint | 是 |  | mentor.mentor_id |

### 科研参与记录 research_record

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `research_record_id` | 唯一标识 | bigint | 否 | identity |  |
| `member_role` | 参与角色 | text | 否 |  |  |
| `contribution` | 具体贡献 | text | 否 |  |  |
| `joined_on` | 加入日期 | date | 否 |  |  |
| `left_on` | 退出日期 | date | 是 |  |  |
| `student_id` | 拥有科研记录 | bigint | 否 |  | student.student_id |
| `project_id` | 对应课题 | bigint | 否 |  | research_project.project_id |

### 标签分类 tag_category

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `category_id` | 唯一标识 | bigint | 否 | identity |  |
| `category_code` | 分类代码 | varchar(24) | 否 |  |  |
| `category_name` | 分类名称 | text | 否 |  |  |
| `description` | 分类说明 | text | 否 |  |  |

### 标签 tag

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `tag_id` | 唯一标识 | bigint | 否 | identity |  |
| `tag_code` | 标签代码 | varchar(64) | 否 |  |  |
| `tag_name` | 标签名称 | varchar(80) | 否 |  |  |
| `description` | 能力等级说明 | text | 否 |  |  |
| `category_id` | 包含标签 | bigint | 否 |  | tag_category.category_id |

### 学生能力标签 student_tag

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `student_tag_id` | 唯一标识 | bigint | 否 | identity |  |
| `level` | 能力等级 | smallint | 否 |  |  |
| `review_status` | 审核状态 | varchar(24) | 否 | 'pending' |  |
| `submitted_at` | 提交时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `student_id` | 申报能力 | bigint | 否 |  | student.student_id |
| `tag_id` | 定义能力标签 | bigint | 否 |  | tag.tag_id |

### 标签证据 tag_evidence

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `evidence_id` | 唯一标识 | bigint | 否 | identity |  |
| `evidence_kind` | 证据类型 | varchar(24) | 否 |  |  |
| `description` | 证据说明 | text | 否 |  |  |
| `submitted_at` | 提交时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `student_tag_id` | 提供证据 | bigint | 否 |  | student_tag.student_tag_id |
| `course_record_id` | 课程来源 | bigint | 是 |  | course_record.course_record_id |
| `competition_record_id` | 竞赛来源 | bigint | 是 |  | competition_record.competition_record_id |
| `research_record_id` | 科研来源 | bigint | 是 |  | research_record.research_record_id |

### 标签审核 tag_review

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `review_id` | 唯一标识 | bigint | 否 | identity |  |
| `decision` | 审核结论 | varchar(24) | 否 |  |  |
| `comment` | 审核意见 | text | 否 |  |  |
| `reviewed_at` | 审核时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `student_tag_id` | 接受审核 | bigint | 否 |  | student_tag.student_tag_id |
| `reviewer_id` | 执行审核 | bigint | 否 |  | account.account_id |

### 学生兴趣 student_interest

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `interest_id` | 唯一标识 | bigint | 否 | identity |  |
| `priority` | 兴趣优先级 | smallint | 否 |  |  |
| `created_at` | 设置时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `student_id` | 设置兴趣 | bigint | 否 |  | student.student_id |
| `tag_id` | 定义兴趣标签 | bigint | 否 |  | tag.tag_id |

### 推荐对象 recommendation_target

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `target_id` | 唯一标识 | bigint | 否 | identity |  |
| `target_kind` | 对象类型 | varchar(24) | 否 |  |  |
| `headline` | 展示标题 | text | 否 |  |  |
| `summary` | 推荐对象简介 | text | 否 |  |  |
| `status` | 发布状态 | varchar(24) | 否 | 'draft' |  |
| `deadline` | 截止时间 | timestamptz | 是 |  |  |
| `created_at` | 创建时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `mentor_id` | 导师推荐入口 | bigint | 是 |  | mentor.mentor_id |
| `project_id` | 课题推荐入口 | bigint | 是 |  | research_project.project_id |
| `competition_id` | 竞赛推荐入口 | bigint | 是 |  | competition.competition_id |
| `publisher_id` | 发布对象 | bigint | 否 |  | account.account_id |

### 对象标签要求 target_requirement

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `requirement_id` | 唯一标识 | bigint | 否 | identity |  |
| `required_level` | 要求等级 | smallint | 否 |  |  |
| `importance` | 重要性 | smallint | 否 |  |  |
| `target_id` | 配置要求 | bigint | 否 |  | recommendation_target.target_id |
| `tag_id` | 定义要求标签 | bigint | 否 |  | tag.tag_id |

### 推荐策略 recommendation_policy

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `policy_id` | 唯一标识 | bigint | 否 | identity |  |
| `version_code` | 版本号 | varchar(32) | 否 |  |  |
| `policy_name` | 策略名称 | text | 否 |  |  |
| `ability_weight` | 能力权重 | numeric(3,2) | 否 |  |  |
| `interest_weight` | 兴趣权重 | numeric(3,2) | 否 |  |  |
| `is_active` | 当前启用 | boolean | 否 | false |  |
| `created_at` | 创建时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |

### 画像快照 profile_snapshot

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `snapshot_id` | 唯一标识 | bigint | 否 | identity |  |
| `version_no` | 学生内版本号 | integer | 否 |  |  |
| `snapshot_data` | 历史画像内容 | jsonb | 否 |  |  |
| `created_at` | 生成时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `student_id` | 保存画像 | bigint | 否 |  | student.student_id |

### 推荐批次 recommendation_run

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `run_id` | 唯一标识 | bigint | 否 | identity |  |
| `generated_at` | 生成时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `snapshot_id` | 作为计算输入 | bigint | 否 |  | profile_snapshot.snapshot_id |
| `policy_id` | 使用策略版本 | bigint | 否 |  | recommendation_policy.policy_id |

### 推荐结果 recommendation_item

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `item_id` | 唯一标识 | bigint | 否 | identity |  |
| `ability_score` | 能力得分 | numeric(5,2) | 否 |  |  |
| `interest_score` | 兴趣得分 | numeric(5,2) | 否 |  |  |
| `total_score` | 综合得分 | numeric(5,2) | 否 |  |  |
| `explanation_data` | 评分解释及要求快照 | jsonb | 否 |  |  |
| `run_id` | 产生结果 | bigint | 否 |  | recommendation_run.run_id |
| `target_id` | 获得评分 | bigint | 否 |  | recommendation_target.target_id |

### 推荐反馈 recommendation_feedback

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `feedback_id` | 唯一标识 | bigint | 否 | identity |  |
| `action` | 反馈类型 | varchar(24) | 否 |  |  |
| `reason` | 反馈理由 | text | 是 |  |  |
| `occurred_at` | 发生时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `item_id` | 记录反馈 | bigint | 否 |  | recommendation_item.item_id |

### 隐私授权 privacy_grant

| 列 | 含义 | PostgreSQL 类型 | 可空 | 默认值 | 引用 |
| --- | --- | --- | --- | --- | --- |
| `grant_id` | 唯一标识 | bigint | 否 | identity |  |
| `scope` | 资料范围 | varchar(24) | 否 |  |  |
| `granted_at` | 授权时间 | timestamptz | 否 | CURRENT_TIMESTAMP |  |
| `expires_at` | 到期时间 | timestamptz | 是 |  |  |
| `revoked_at` | 撤销时间 | timestamptz | 是 |  |  |
| `student_id` | 主动授权 | bigint | 否 |  | student.student_id |
| `mentor_id` | 接收授权 | bigint | 否 |  | mentor.mentor_id |

