# RERUN NOTE — 2026-11-29 quota 撞墙补跑

## 背景
2026-11-28 晚的 soft 全量批（run_date=20261127_full_us_state）在 userbench 收尾阶段撞上
OpenRouter **个人 key** 的 $10 日额度墙（~23:33 本地）。根因：`~/.zshrc` 导出的
`OPENROUTER_API_KEY` 抢在 `.env` 项目 key 之前生效（脚本 `_load_dotenv` 用 setdefault，
环境变量优先）。撞墙批次的 judge/生成调用全部 403，判决记为 `em=None`。

## 补跑（2026-11-29，本目录）
- 工具：`test/rerun_failed_traces.py`（driver，填充脚本全局 `em_convert_records` 精确过滤，
  未改动原脚本）；filter 清单：`rerun_failed_20261129_filter.jsonl`
- 配置与原批次一致：generator/judge = deepseek-v4.1-flash，judge prompt = `em_judge/core.py`（中文），
  Mode=last，MAX_EM_ATTEMPTS=3
- key：从 Hermes bash 启动（无 zshrc 残留），走 `.env` 项目 key
- 范围：仅补跑最终判决为 `em=None` 的 trace（judge_records 按 trace 取最后一条判定）。
  真 false（三轮打满未中）的 trace **未**重跑，保持协议口径。

## 结果（state）
- 补跑 98 条：命中 91（原始即中 1 + 重试后 90），7 条三轮未中
- 合并后全量：98 traces = 91 hit (92.9%) + 7 false，零 None 残留
- em_converted_state.jsonl：0 → 91 行

## 结果（userbench，见同项目 userbench/20261127_full_us_state/）
- 补跑 262 条：命中 220（原始 6 + 重试 214），42 条未中
- 合并后全量：2,538 traces = 2,138 hit (84.2%) + 400 false，零 None 残留

## 分析口径（重要）
judge_records.jsonl 含撞墙期的 `em=None` 旧行与补跑新行，**统计时按 (trace_id, trial_id)
取时间序最后一条判决**（last-wins）。em_converted 无此问题（只写命中，无重复）。

## 花费
补跑估算 $3.13（token 重构法，峰时价；judge 994 次 + generator 634 次）。
撞墙的原批次在 personal key 上消耗 $10.01（日额度打满）。
