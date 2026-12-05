# 系统架构与数据契约规范 (`SPEC`)

## 1. 模块依赖拓扑（严格 DAG）

```text
manual_splitter (M1) ──┐
                       ├──► role_gatekeeper (M3) ──► superseded_prune (M5) ──► dense_lex_merge (M4) ──► answer_verifier (M6) ──┐
coref_resolver  (M2) ──┴──────────────────────────────────────────────────────► dense_lex_merge (M4)                           ├──► safety_transcript (M7)
                                                                                                                               │
core/sop_ledger.py (SQLite WAL) ◄──────────────────────────────────── M3 / M5 / M7 ────────────────────────────────────────────┘
```

跨模块引用仅允许通过各子包公开门面（`__init__.py`、`contracts.py`、`service.py`），禁止跨模块直接导入内部算法引擎文件。

## 2. SQLite WAL 持久化表结构

| 表名 | 主键 | 关键字段 | 跨模块状态传播作用 |
| --- | --- | --- | --- |
| `sop_revisions` | `rev_id` | `doc_id`, `workshop_unit`, `ex_zone`, `min_clearance`, `effective_from`, `effective_to`, `status`, `lock_version`, `body` | 规程版本与生效时间窗权威数据源 |
| `superseded_tombstones` | `rev_id` | `doc_id`, `replaced_by_rev_id`, `reason`, `superseded_at` | 记录已废止修订版，驱动检索期强制剔除 |
| `operators` | `operator_id` | `role`, `clearance_level`, `authorized_units_json`, `certifications_json`, `temporary_suspended`, `lock_version` | 操作员岗位密级、持证及临时停岗状态 |
| `acl_rules` | `rule_id` | `rule_kind`, `effect`, `priority`, `role`, `workshop_unit`, `ex_zone`, `required_cert`, `reason_code`, `lock_version` | 显式优先级权限仲裁规则表 |
| `retrieval_cache` | `cache_key` | `normalized_query`, `operator_id`, `policy_epoch_digest`, `payload_json`, `invalidated` | 绑定纪元摘要的检索结果缓存，版本或权限变更时自动失效 |
| `safety_transcripts` | `transcript_id` | `session_id`, `operator_id`, `verdict`, `reason_code`, `policy_epoch_digest`, `cache_hit`, `calibrated_confidence`, `prev_hash`, `record_hash` | 篡改可检测的安全审计笔录链 |

## 3. 版本与权限跨模块传播协议

1. **纪元摘要计算**：`policy_epoch_digest = SHA256(config_digest || sop_revisions || superseded_tombstones || operators || acl_rules)[:24]`。
2. **乐观锁写事务**：`supersede_revision_tx` 与 `update_operator_tx` 均在 SQLite `BEGIN IMMEDIATE` 中验证 `lock_version == expected_lock_version`，更新成功时 `lock_version + 1` 并立即执行 `UPDATE retrieval_cache SET invalidated = 1 WHERE invalidated = 0`。
3. **缓存读取强校验**：读取缓存同时校验 `cache_key`（含 `acl_context_digest` 与最新 `policy_epoch_digest`）及 `invalidated == 0`，杜绝返回废止规程或旧权限下的陈旧答复。

## 4. HTTP API 契约

| 方法与路径 | 请求体 / 查询参数 | 成功响应 | 错误码 |
| --- | --- | --- | --- |
| `GET /healthz` | 无 | `200` `{status, journal_mode, policy_epoch_digest, cache_stats}` | — |
| `GET /routes` | 无 | `200` `{routes: [...]}` | — |
| `POST /api/ask` | `{session_id, operator_id, query, query_time?, history?}` | `200` `ShiftQueryResponse`（含 `verdict`, `reason_code`, `cited_rev_ids`, `clause_traces`, `record_hash`） | `400` 缺字段，`404` 未知操作员 |
| `POST /api/supersede` | `{old_rev_id, expected_lock_version, reason, new_revision?}` | `200` `SupersedeReceipt` | `400` 缺字段，`409` 乐观锁冲突或时间窗重叠 |
| `POST /api/roles` | `{operator_id, expected_lock_version, role?, clearance_level?, temporary_suspended?}` | `200` 更新回执与新纪元摘要 | `400` 缺字段，`409` 乐观锁冲突 |
| `GET /api/revisions` | `?doc_id=...` | `200` `{revisions, tombstones, window_conflicts}` | — |
| `GET /api/transcripts` | `?limit=30&session_id=...` | `200` `{count, chain_verification, transcripts}` | — |

## 5. 裁决与原因码枚举

- `GROUNDED_ANSWER` / `VERIFIED_ACTIVE_SOP`：通过权限校验、现行有效规程核验、温度校准及逐句溯源的可执行答复。若问询带现场温度读数，答复文本附「现场读数 vs 现行联锁阈值」风险提示（`risk_notices`）。
- `DENIED_BY_ACL` / `DENY_OPERATOR_TEMP_SUSPENDED` | `DENY_EX_ZONE_NO_CERT` | `DENY_CLEARANCE_INSUFFICIENT` | `DENY_NO_WHITELIST_MATCH`：岗位、防爆区持证或临时停岗权限拦截。
- `REFUSED_UNGROUNDED_HAZARD` / `HAZARDOUS_OPERATION_UNGROUNDED`：检测到高危违规操作**请求**（短接联锁、强行开阀等），显式拒答。引用/否定上下文（如培训引用「严禁短接联锁」，`hazard_context=CITED`）不触发拒答，改按现行条款作答并提示风险。
- `REFUSED_INTERLOCK_TRIGGERED` / `FIELD_READING_EXCEEDS_INTERLOCK_THRESHOLD`：现场温度读数 ≥ 现行有效联锁触发阈值且求继续操作时，禁止放行并输出停机处置（引用【联锁条件】与【应急处置】原文）。阈值随现行修订版自动改判，`threshold_assessment` 记录 `reading/threshold/exceeded/rev_id`。
- `REFUSED_INSUFFICIENT_EVIDENCE` / `OOD_EQUIPMENT_OR_LOW_SUPPORT` | `NO_ACTIVE_AUTHORIZED_EVIDENCE` | `CLAUSE_VERIFICATION_FAILED`：OOD 设备位号、校准置信度低于安全阈值或逐句溯源失败，显式拒答。

## 6. 阈值与联锁标记核验

`answer_verifier` 在检索后再次读取切块登记的 `is_interlock` / `thresholds` 元数据：

1. 从问询中提取带现场标记（现场/当前/实测/读数等）的温度读数，并对照同设备 `【联锁条件】` 分块登记的 `≥xx℃` 阈值；缺失元数据时回退解析原文。
2. 若联锁标记分块排序低于普通步骤，仍以联锁分块作为证据焦点，避免「步骤2 正常操作温度」覆盖联锁阈值。
3. 读数 ≥ 阈值时不再放行「继续操作」，返回 `REFUSED_INTERLOCK_TRIGGERED` 并附停机处置；读数 < 阈值时正常答复但在 `risk_notices` 中显式提示读数与阈值。
4. 因阈值随 `policy_epoch_digest` 绑定缓存键，换版后同一读数自动按新阈值改判；换版失败保留上一版答复与缓存，只有成功提交才失效缓存。
