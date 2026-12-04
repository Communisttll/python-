# 实体与关系字典

概念模型包含 **23 个实体、34 条关系**。本文件由 `models/conceptual-model.json` 生成。
类型为逻辑类型；外键列在 LDM 阶段迁移。文档型字段表示有意保存的历史画像或计算投影。

## 实体总表

| 编号 | 分域 | 实体 | 英文代码 | 业务含义 |
| --- | --- | --- | --- | --- |
| E01 | 账户身份 | 账户 | `account` | 统一登录身份与角色；管理员直接使用账户角色。 |
| E02 | 账户身份 | 学生 | `student` | 学生业务档案，姓名从账户获取。 |
| E03 | 账户身份 | 导师 | `mentor` | 教师或导师业务档案。 |
| E04 | 经历档案 | 课程 | `course` | 课程目录，同一课程可有不同学期的学习记录。 |
| E05 | 经历档案 | 课程记录 | `course_record` | 学生在某学期的课程成绩事实。 |
| E06 | 经历档案 | 竞赛 | `competition` | 按赛季区分的竞赛目录，也是竞赛推荐的基础对象。 |
| E07 | 经历档案 | 竞赛记录 | `competition_record` | 学生在竞赛中的角色与获奖记录。 |
| E08 | 经历档案 | 科研课题 | `research_project` | 科研课题或既往科研项目；校外经历可暂不关联系统内导师。 |
| E09 | 经历档案 | 科研参与记录 | `research_record` | 学生参与课题的角色、贡献和时间范围。 |
| E10 | 标签与证据 | 标签分类 | `tag_category` | 课程、技能、竞赛、科研四类可维护标签目录。 |
| E11 | 标签与证据 | 标签 | `tag` | 可用于能力、兴趣和机会要求的共同词汇。 |
| E12 | 标签与证据 | 学生能力标签 | `student_tag` | 学生申报的能力等级与当前审核状态。 |
| E13 | 标签与证据 | 标签证据 | `tag_evidence` | 能力标签的来源材料；具体经历来源至多选择一种，自述可无经历外键。 |
| E14 | 标签与证据 | 标签审核 | `tag_review` | 追加保存管理员对标签证据的审核结论。 |
| E15 | 标签与证据 | 学生兴趣 | `student_interest` | 独立于已验证能力的研究兴趣及优先级。 |
| E16 | 推荐目标 | 推荐对象 | `recommendation_target` | 导师、课题、竞赛的统一推荐目录；按类型关联唯一基础对象。 |
| E17 | 推荐目标 | 对象标签要求 | `target_requirement` | 推荐对象对标签的等级要求和重要性。 |
| E18 | 画像与推荐 | 推荐策略 | `recommendation_policy` | 不可变的评分策略版本，初始为能力80%、兴趣20%。 |
| E19 | 画像与推荐 | 画像快照 | `profile_snapshot` | 推荐时使用的历史画像，包括审核能力、兴趣和证据摘要。 |
| E20 | 画像与推荐 | 推荐批次 | `recommendation_run` | 一次正式推荐计算，固定画像输入和策略版本。 |
| E21 | 画像与推荐 | 推荐结果 | `recommendation_item` | 一个批次对一个目标的分项得分与当时的要求、证据和差距。 |
| E22 | 画像与推荐 | 推荐反馈 | `recommendation_feedback` | 记录每次点击和学生的推荐态度。 |
| E23 | 隐私授权 | 隐私授权 | `privacy_grant` | 学生向指定导师开放指定资料范围，可到期或撤销。 |

## 关系与基数

父端基数表示一条子记录对应的父记录数量，子端基数表示一条父记录可关联的子记录数量。

| 编号 | 父实体 | 子实体 | 业务关系 | 父端 | 子端 | 计划迁移的外键 |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 账户 | 学生 | 对应学生档案 | 1 | 0..1 | `account_id` |
| R02 | 账户 | 导师 | 对应导师档案 | 1 | 0..1 | `account_id` |
| R03 | 学生 | 课程记录 | 拥有课程记录 | 1 | 0..N | `student_id` |
| R04 | 课程 | 课程记录 | 对应课程 | 1 | 0..N | `course_id` |
| R05 | 学生 | 竞赛记录 | 拥有参赛记录 | 1 | 0..N | `student_id` |
| R06 | 竞赛 | 竞赛记录 | 对应竞赛 | 1 | 0..N | `competition_id` |
| R07 | 导师 | 科研课题 | 指导课题 | 0..1 | 0..N | `mentor_id` |
| R08 | 学生 | 科研参与记录 | 拥有科研记录 | 1 | 0..N | `student_id` |
| R09 | 科研课题 | 科研参与记录 | 对应课题 | 1 | 0..N | `project_id` |
| R10 | 标签分类 | 标签 | 包含标签 | 1 | 0..N | `category_id` |
| R11 | 学生 | 学生能力标签 | 申报能力 | 1 | 0..N | `student_id` |
| R12 | 标签 | 学生能力标签 | 定义能力标签 | 1 | 0..N | `tag_id` |
| R13 | 学生能力标签 | 标签证据 | 提供证据 | 1 | 0..N | `student_tag_id` |
| R14 | 课程记录 | 标签证据 | 课程来源 | 0..1 | 0..N | `course_record_id` |
| R15 | 竞赛记录 | 标签证据 | 竞赛来源 | 0..1 | 0..N | `competition_record_id` |
| R16 | 科研参与记录 | 标签证据 | 科研来源 | 0..1 | 0..N | `research_record_id` |
| R17 | 学生能力标签 | 标签审核 | 接受审核 | 1 | 0..N | `student_tag_id` |
| R18 | 账户 | 标签审核 | 执行审核 | 1 | 0..N | `reviewer_id` |
| R19 | 导师 | 推荐对象 | 导师推荐入口 | 0..1 | 0..1 | `mentor_id` |
| R20 | 科研课题 | 推荐对象 | 课题推荐入口 | 0..1 | 0..1 | `project_id` |
| R21 | 竞赛 | 推荐对象 | 竞赛推荐入口 | 0..1 | 0..1 | `competition_id` |
| R22 | 账户 | 推荐对象 | 发布对象 | 1 | 0..N | `publisher_id` |
| R23 | 推荐对象 | 对象标签要求 | 配置要求 | 1 | 0..N | `target_id` |
| R24 | 标签 | 对象标签要求 | 定义要求标签 | 1 | 0..N | `tag_id` |
| R25 | 学生 | 学生兴趣 | 设置兴趣 | 1 | 0..N | `student_id` |
| R26 | 标签 | 学生兴趣 | 定义兴趣标签 | 1 | 0..N | `tag_id` |
| R27 | 学生 | 画像快照 | 保存画像 | 1 | 0..N | `student_id` |
| R28 | 画像快照 | 推荐批次 | 作为计算输入 | 1 | 0..N | `snapshot_id` |
| R29 | 推荐策略 | 推荐批次 | 使用策略版本 | 1 | 0..N | `policy_id` |
| R30 | 推荐批次 | 推荐结果 | 产生结果 | 1 | 0..N | `run_id` |
| R31 | 推荐对象 | 推荐结果 | 获得评分 | 1 | 0..N | `target_id` |
| R32 | 推荐结果 | 推荐反馈 | 记录反馈 | 1 | 0..N | `item_id` |
| R33 | 学生 | 隐私授权 | 主动授权 | 1 | 0..N | `student_id` |
| R34 | 导师 | 隐私授权 | 接收授权 | 1 | 0..N | `mentor_id` |

推荐对象三条可选关系必须按对象类型恰好选择一条；证据的三条经历来源关系最多选择一条。
学生角色、审核人与发布人的角色规则、证据归属等跨实体规则详见 E-R 设计说明。

## 属性字典

### 账户 account

统一登录身份与角色；管理员直接使用账户角色。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `account_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `login_name` | 登录名 | 文本 | 是 |  |
| `password_hash` | 密码散列 | 文本 | 是 |  |
| `display_name` | 显示姓名 | 文本 | 是 |  |
| `role` | 用户角色 | 代码值 | 是 |  |
| `status` | 账户状态 | 代码值 | 是 |  |
| `created_at` | 创建时间 | 日期时间 | 是 |  |

### 学生 student

学生业务档案，姓名从账户获取。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `student_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `student_no` | 学号 | 文本 | 是 |  |
| `major` | 专业 | 文本 | 是 |  |
| `cohort` | 入学年级 | 整数 | 是 |  |
| `bio` | 自我介绍 | 文本 | 否 |  |

LDM 计划迁移：`account_id` → `account`（必填，唯一）。

### 导师 mentor

教师或导师业务档案。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `mentor_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `staff_no` | 教师编号 | 文本 | 是 |  |
| `department` | 院系或单位 | 文本 | 是 |  |
| `title` | 职称 | 文本 | 是 |  |
| `bio` | 研究方向介绍 | 文本 | 是 |  |

LDM 计划迁移：`account_id` → `account`（必填，唯一）。

### 课程 course

课程目录，同一课程可有不同学期的学习记录。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `course_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `course_code` | 课程代码 | 文本 | 是 |  |
| `course_name` | 课程名称 | 文本 | 是 |  |
| `credits` | 学分 | 定点数 | 是 |  |

### 课程记录 course_record

学生在某学期的课程成绩事实。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `course_record_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `term` | 学期 | 文本 | 是 |  |
| `grade` | 成绩 | 定点数 | 是 |  |
| `recorded_at` | 录入时间 | 日期时间 | 是 |  |

LDM 计划迁移：`student_id` → `student`（必填）；`course_id` → `course`（必填）。

### 竞赛 competition

按赛季区分的竞赛目录，也是竞赛推荐的基础对象。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `competition_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `competition_name` | 竞赛名称 | 文本 | 是 |  |
| `competition_level` | 竞赛级别 | 代码值 | 是 |  |
| `season` | 赛季 | 文本 | 是 |  |
| `organizer` | 主办方 | 文本 | 是 |  |

### 竞赛记录 competition_record

学生在竞赛中的角色与获奖记录。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `competition_record_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `member_role` | 参赛角色 | 文本 | 是 |  |
| `award` | 奖项或参与情况 | 文本 | 是 |  |
| `participated_on` | 参与日期 | 日期 | 是 |  |

LDM 计划迁移：`student_id` → `student`（必填）；`competition_id` → `competition`（必填）。

### 科研课题 research_project

科研课题或既往科研项目；校外经历可暂不关联系统内导师。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `project_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `project_title` | 课题名称 | 文本 | 是 |  |
| `research_direction` | 研究方向 | 文本 | 是 |  |
| `summary` | 课题简介 | 文本 | 是 |  |
| `status` | 课题状态 | 代码值 | 是 |  |
| `starts_on` | 开始日期 | 日期 | 是 |  |
| `ends_on` | 结束日期 | 日期 | 否 |  |

LDM 计划迁移：`mentor_id` → `mentor`（可空）。

### 科研参与记录 research_record

学生参与课题的角色、贡献和时间范围。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `research_record_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `member_role` | 参与角色 | 文本 | 是 |  |
| `contribution` | 具体贡献 | 文本 | 是 |  |
| `joined_on` | 加入日期 | 日期 | 是 |  |
| `left_on` | 退出日期 | 日期 | 否 |  |

LDM 计划迁移：`student_id` → `student`（必填）；`project_id` → `research_project`（必填）。

### 标签分类 tag_category

课程、技能、竞赛、科研四类可维护标签目录。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `category_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `category_code` | 分类代码 | 代码值 | 是 |  |
| `category_name` | 分类名称 | 文本 | 是 |  |
| `description` | 分类说明 | 文本 | 是 |  |

### 标签 tag

可用于能力、兴趣和机会要求的共同词汇。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `tag_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `tag_code` | 标签代码 | 代码值 | 是 |  |
| `tag_name` | 标签名称 | 文本 | 是 |  |
| `description` | 能力等级说明 | 文本 | 是 |  |

LDM 计划迁移：`category_id` → `tag_category`（必填）。

### 学生能力标签 student_tag

学生申报的能力等级与当前审核状态。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `student_tag_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `level` | 能力等级 | 整数 | 是 |  |
| `review_status` | 审核状态 | 代码值 | 是 |  |
| `submitted_at` | 提交时间 | 日期时间 | 是 |  |

LDM 计划迁移：`student_id` → `student`（必填）；`tag_id` → `tag`（必填）。

### 标签证据 tag_evidence

能力标签的来源材料；具体经历来源至多选择一种，自述可无经历外键。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `evidence_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `evidence_kind` | 证据类型 | 代码值 | 是 |  |
| `description` | 证据说明 | 文本 | 是 |  |
| `submitted_at` | 提交时间 | 日期时间 | 是 |  |

LDM 计划迁移：`student_tag_id` → `student_tag`（必填）；`course_record_id` → `course_record`（可空）；`competition_record_id` → `competition_record`（可空）；`research_record_id` → `research_record`（可空）。

### 标签审核 tag_review

追加保存管理员对标签证据的审核结论。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `review_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `decision` | 审核结论 | 代码值 | 是 |  |
| `comment` | 审核意见 | 文本 | 是 |  |
| `reviewed_at` | 审核时间 | 日期时间 | 是 |  |

LDM 计划迁移：`student_tag_id` → `student_tag`（必填）；`reviewer_id` → `account`（必填）。

### 学生兴趣 student_interest

独立于已验证能力的研究兴趣及优先级。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `interest_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `priority` | 兴趣优先级 | 整数 | 是 |  |
| `created_at` | 设置时间 | 日期时间 | 是 |  |

LDM 计划迁移：`student_id` → `student`（必填）；`tag_id` → `tag`（必填）。

### 推荐对象 recommendation_target

导师、课题、竞赛的统一推荐目录；按类型关联唯一基础对象。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `target_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `target_kind` | 对象类型 | 代码值 | 是 |  |
| `headline` | 展示标题 | 文本 | 是 |  |
| `summary` | 推荐对象简介 | 文本 | 是 |  |
| `status` | 发布状态 | 代码值 | 是 |  |
| `deadline` | 截止时间 | 日期时间 | 否 |  |
| `created_at` | 创建时间 | 日期时间 | 是 |  |

LDM 计划迁移：`mentor_id` → `mentor`（可空，唯一）；`project_id` → `research_project`（可空，唯一）；`competition_id` → `competition`（可空，唯一）；`publisher_id` → `account`（必填）。

### 对象标签要求 target_requirement

推荐对象对标签的等级要求和重要性。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `requirement_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `required_level` | 要求等级 | 整数 | 是 |  |
| `importance` | 重要性 | 整数 | 是 |  |

LDM 计划迁移：`target_id` → `recommendation_target`（必填）；`tag_id` → `tag`（必填）。

### 推荐策略 recommendation_policy

不可变的评分策略版本，初始为能力80%、兴趣20%。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `policy_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `version_code` | 版本号 | 文本 | 是 |  |
| `policy_name` | 策略名称 | 文本 | 是 |  |
| `ability_weight` | 能力权重 | 定点数 | 是 |  |
| `interest_weight` | 兴趣权重 | 定点数 | 是 |  |
| `is_active` | 当前启用 | 布尔值 | 是 |  |
| `created_at` | 创建时间 | 日期时间 | 是 |  |

### 画像快照 profile_snapshot

推荐时使用的历史画像，包括审核能力、兴趣和证据摘要。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `snapshot_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `version_no` | 学生内版本号 | 整数 | 是 |  |
| `snapshot_data` | 历史画像内容 | 历史文档投影 | 是 |  |
| `created_at` | 生成时间 | 日期时间 | 是 |  |

LDM 计划迁移：`student_id` → `student`（必填）。

### 推荐批次 recommendation_run

一次正式推荐计算，固定画像输入和策略版本。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `run_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `generated_at` | 生成时间 | 日期时间 | 是 |  |

LDM 计划迁移：`snapshot_id` → `profile_snapshot`（必填）；`policy_id` → `recommendation_policy`（必填）。

### 推荐结果 recommendation_item

一个批次对一个目标的分项得分与当时的要求、证据和差距。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `item_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `ability_score` | 能力得分 | 定点数 | 是 |  |
| `interest_score` | 兴趣得分 | 定点数 | 是 |  |
| `total_score` | 综合得分 | 定点数 | 是 |  |
| `explanation_data` | 评分解释及要求快照 | 历史文档投影 | 是 |  |

LDM 计划迁移：`run_id` → `recommendation_run`（必填）；`target_id` → `recommendation_target`（必填）。

### 推荐反馈 recommendation_feedback

记录每次点击和学生的推荐态度。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `feedback_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `action` | 反馈类型 | 代码值 | 是 |  |
| `reason` | 反馈理由 | 文本 | 否 |  |
| `occurred_at` | 发生时间 | 日期时间 | 是 |  |

LDM 计划迁移：`item_id` → `recommendation_item`（必填）。

### 隐私授权 privacy_grant

学生向指定导师开放指定资料范围，可到期或撤销。

| 属性代码 | 含义 | 逻辑类型 | 必填 | 标识 |
| --- | --- | --- | --- | --- |
| `grant_id` | 唯一标识 | 标识符 | 是 | 主标识 |
| `scope` | 资料范围 | 代码值 | 是 |  |
| `granted_at` | 授权时间 | 日期时间 | 是 |  |
| `expires_at` | 到期时间 | 日期时间 | 否 |  |
| `revoked_at` | 撤销时间 | 日期时间 | 否 |  |

LDM 计划迁移：`student_id` → `student`（必填）；`mentor_id` → `mentor`（必填）。

