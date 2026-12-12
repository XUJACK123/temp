"""Show progress and frozen results from the server-side tail-first campaign."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
LONG = ROOT / "long_120m"
HKT = timezone(timedelta(hours=8))
SHORT_STAGES = {
    "training": "PPO 短训", "reward_replay": "奖励回放", "warm_prefix": "准备采样",
    "probe_review": "2 分钟冻结复评", "held_review": "独立冻结复评",
    "searching_seated_transfer": "搜索完整坐姿换载", "paired_seated_transfer": "配对复核换载",
    "searching_loaded_lift": "带载动作搜索", "paired_support_review": "配对复核载荷",
    "probing_control_authority": "检查髋膝动作幅度", "independent_complete_seated": "完整坐姿复核",
    "collecting_seated_transfer_examples": "采集换载样本", "capturing_original_tail_actions": "采集原策略起步动作",
    "checking_complete_transfer_policy": "冻结复核换载策略", "measuring_student_handoff": "配对检查学生接管",
    "matching_full_seated_chain": "核对连续动作接段", "independent_full_seated_chain": "复跑完整坐地动作",
    "collecting_recoverable_states": "采学生可纠偏状态", "frozen_recovery_review": "纠偏策略冻结复评",
    "capturing_sustained_loaded_prefix": "采集连续分重状态",
}
SHORT_RUNS = {
    "run_complete_transfer_policy": "fit_complete_transfer", "search_seated_higher_support": "seated_higher_support",
    "natural_support_three_piece": "natural_support_three_piece", "natural_support_policy_handoff": "natural_support_policy_handoff",
    "search_seated_near_lift": "seated_near_lift", "natural_support_continuous_chain": "natural_support_continuous_chain",
    "fit_handoff_recovery": "fit_handoff_recovery", "search_seated_into_lift": "seated_into_lift",
    "run_handoff_recovery_ppo": "handoff_recovery_ppo",
    "actual_loaded_prefix": "actual_loaded_prefix_test", "actual_loaded_prefix_search": "actual_loaded_prefix_test",
    "actual_loaded_prefix_full_review": "actual_loaded_prefix_test",
}


def get(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def running_pid(name):
    try:
        pid=int((ROOT/f"{name}.pid").read_text())
        state=(Path("/proc")/str(pid)/"stat").read_text().rsplit(") ",1)[1][0]
        return state not in {"Z","X"}
    except (OSError,ValueError,IndexError):
        return False


def show_batches(review):
    for batch in review.get("batches", []):
        row = batch["rows"][1]
        print(f"  种子 {batch['seed']} | 翘尾 {row['tail']}/{row['n']} | 正式换载 {row['transfer']}/{row['n']} | "
              f"3 mm 带载抬腹 {row['lift']}/{row['n']} | 5 mm {row['lift5']}/{row['n']} | 髋角停机 {row['hip']}")


def show():
    print(f"[{datetime.now(HKT):%m-%d %H:%M:%S HKT}]")
    state = get(LONG / "status.json")
    if not state:
        tracked = {"run_loaded_support_curriculum":"loaded_support_curriculum",
                   "seated_equilibrium_search":"seated_equilibrium_search",
                   "search_fifty_support":"search_fifty_support", "tail_actuation":"tail_actuation",
                   "run_fifty_approach_v2":"fifty_approach_v2", "natural_support_braked":"natural_support_braked",
                   "natural_transfer_demonstrations":"natural_transfer_demonstrations",
                   "fit_complete_transfer":"fit_complete_transfer", **SHORT_RUNS}
        newer = [get(ROOT/name/"status.json") for name,process in tracked.items() if running_pid(process)]
        running = [row for row in newer if row.get("stage") in SHORT_STAGES]
        guide = get(ROOT / "run_guided_extension" / "status.json") or get(
            ROOT / "run_guided_hip_v9" / "status.json") or get(ROOT / "hip_exploration_preflight_v9" / "status.json")
        full = ROOT / "run_guided_extended_freeze" / "round_13"
        print("2 小时长训尚未启动。")
        for current in sorted(running,key=lambda row:row.get("unix",0),reverse=True):
            details = [SHORT_STAGES[current["stage"]]]
            if "iteration" in current:
                details.append(f"第 {current['iteration']} 轮动作搜索")
            if "net_seconds" in current:
                details.append(f"净训练 {current['net_seconds']:.0f} 秒")
            if "seed" in current:
                details.append(f"种子 {current['seed']}")
            print("  " + " | ".join(details))
        recent = sorted(ROOT.glob("run_handoff_recovery_ppo/round_*/held.json"))
        recent += sorted(ROOT.glob("run_handoff_recovery_ppo/round_*/probe.json")) if not recent else []
        if recent:
            latest=get(recent[-1])
            print(f"第 {int(recent[-1].parent.name.rsplit('_',1)[-1])} 轮冻结复评")
            show_batches(latest)
            return False
        latest = get(ROOT / "run_complete_transfer_policy" / "round_16" / "probe.json")
        if latest:
            print("第 16 轮 2 分钟冻结复评")
            show_batches(latest)
            return False
        result = get(full / "held.json")
        if result:
            print("15 秒完整坐姿冻结复评")
            show_batches(result)
            return not result["qualified"]
        if get(full / "status.json").get("stage") == "full_15s_review":
            print("正在做 15 秒完整坐姿冻结复评。")
            return False
        result = get(ROOT / "run_guided_extension" / "round_13" / "held.json")
        if result:
            print("前 2 秒冻结复评")
            show_batches(result)
            return False
        if guide:
            print(f"最新短测状态 {guide['stage']}，净训练 {guide.get('net_seconds', 0):.0f} 秒")
        return False
    elapsed = state.get("net_seconds", 0.)
    print(f"状态 {state['stage']} | 净训练 {elapsed / 60.:.1f}/120 分钟 | PPO #{state.get('update', 0)}")
    if state.get("frames_per_s"):
        print(f"{state.get('worlds', 0):,} 并行 | 每秒有效决策 {state['frames_per_s']:,.0f}")
    if state.get("eta"):
        print(f"预计净训练结束 {datetime.fromtimestamp(state['eta'], HKT):%m-%d %H:%M:%S HKT}，复评另计")
    for path in sorted(LONG.glob("eval_*.json")):
        review = get(path)
        if not review:
            continue
        print(f"{review['minute']} 分钟冻结复评")
        show_batches(review)
    if state.get("error"):
        print(state["error"])
    return state["stage"] in {"complete", "failed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        end = show()
        if args.once or end:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
