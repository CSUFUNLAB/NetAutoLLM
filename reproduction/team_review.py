"""Offline proposal, feedback, retrospective and deferred memory worker. No device connections."""
import argparse
from collections import Counter
from pathlib import Path

from closed_set import OPTIONS
from collaboration import detailed
from dual_pool import Board, Library, describe
from experts import ROLES
from frozen_roles import Frozen, choices
from prepare import rows, save
from team_run import checksum, write_lines
from team_score import verify

CRITERIA = {"可行性": "限定在隔离副本，步骤具体且可以实施",
            "有效性": "有对应故障的明确验收指标",
            "成本": "可以用现有记录低成本完成",
            "风险": "不影响在线业务，回退方式明确"}
RUBRIC = ["主题鲜明度", "逻辑完整性", "范围覆盖度", "可理解性"]
LIMITS = ("离线试验约束：只读本次采集，在本地内存副本上用单进程回放一次。"
          "仅用现有资源，不新增设备或服务。与线上完全隔离，不发报文，不改生产配置。"
          "若资源不足则终止，回退时直接丢弃内存副本。")
ANCHORS = ["故障假设和证据是否清楚对应", "是否给出可复核的验证思路，结论有无跳步",
           "是否覆盖关键指标、替代解释、成本及风险", "能否仅凭记录理解并复现检查步骤"]


def guard(text):
    checks = {"限定离线副本": ("离线", "副本", "沙箱", "隔离", "回放"),
              "补充验收指标": ("验收", "检查", "确认", "验证", "对比"),
              "说明回退": ("恢复", "回退", "还原", "撤销", "丢弃", "销毁", "回滚")}
    missing = [reason for reason, terms in checks.items() if not any(t in text for t in terms)]
    if any(t in text.lower() for t in ("sudo ", "ssh ", "systemctl", "rm -", "iptables", "curl ")):
        missing.append("禁止命令")
    if not text.rstrip().endswith(("。", "！", ".", "；", "）")):
        missing.append("输出不完整")
    return missing


def process(engine, library, prediction, seq, bounded=False):
    board = Board({"task": "离线方案复核，严禁实际操作", "decision": prediction["class"],
                   "report": prediction["attempts"][-1]["report"]})
    signal = board.read("source")
    flags = signal["report"]["flags"]
    query = describe(flags)
    k = signal["decision"]
    scenario = OPTIONS[k][1] if k is not None else "拒答，需补采"
    brief = detailed(flags) + "\n待核实的诊断：" + scenario + "。"
    sessions = {r: library.session(r) for r in ("executor", "tester", "reviewer")}
    calls, attempts = [], []

    def system(role, tool):
        guide, n = sessions[role].context(query)
        prompt = "你是离线网络运维" + ROLES[role] + "。" + guide + sessions[role].use(tool, None)
        return prompt, n

    def propose(previous=None):
        sys, matches = system("executor", "rollback_checklist")
        extra = ""
        if previous:
            extra = "\n上一版：" + previous["draft"] + "\n按测试意见重写：" + "，".join(previous["issues"])
        if bounded:
            msg = (brief + "\n" + LIMITS + extra + "\n在以上硬约束内，只写离线对照试验的具体措施和量化验收指标，"
                   "不超过70个字。禁止命令、真实操作或声称已经生效。")
        else:
            msg = brief + extra + "\n只写一条80字以内的离线缓解建议，分措施、验收、回退三句。不得提供命令，不操作真实设备。"
        text, key = engine.forward("executor", [[dict(role="system", content=sys), dict(role="user", content=msg)]], 0)
        calls.append(dict(role="executor", call=key, retrieved=matches))
        return LIMITS + "\n试验内容：" + text if bounded else text

    def test(draft):
        sys, matches = system("tester", "risk_checklist")
        problems = guard(draft)
        if bounded:
            body = draft.removeprefix(LIMITS + "\n试验内容：")
            if not any(t in body for t in ("验收", "确认", "验证", "对比", "检查", "比较", "测量")):
                problems.append("需独立说明如何验证")
            if any(t in body for t in ("上线", "生产环境", "在线修改", "真实设备", "立即重启", "实际部署")):
                problems.append("方案应避免生产操作")
            if not any(t in body for t in ("吞吐", "带宽", "流量", "时延", "丢包", "连接", "停传", "中断", "延迟")):
                problems.append("缺少链路观测指标")
        passed = {}
        for dim, criterion in CRITERIA.items():
            msg = brief + "\n待审提案：" + draft + f"\n仅评估{dim}。是否符合“{criterion}”？"
            logits, key = choices(engine, "tester", sys, msg, ["符合", "不符合或信息不足"])
            calls.append(dict(role="tester", criterion=dim, call=key, retrieved=matches))
            passed[dim] = logits[0] > logits[1]
            if not passed[dim]:
                problems.append(criterion)
        result = {"draft": draft, "passed": passed, "issues": problems}
        attempts.append(result)
        return result

    def review(previous=None):
        sys, matches = system("reviewer", "case_rubric")
        if k is None:
            outcome = "abstain"
            note = "分歧或置信度不足，交人工处理。"
        elif k == 0:
            outcome = "monitor"
            note = "未判定异常，继续观察。"
        else:
            outcome = "manual_review" if previous["issues"] else "offline_checked"
            note = ("需人工修订。" if previous["issues"] else "仅通过离线评审，效果未验证。") + previous["draft"]
        route = signal["report"]["focus"] + ("，已重采" if len(prediction["attempts"]) > 1 else "，首轮")
        case = brief + "\n复核路径：" + route + "。处置：" + note
        scores = []
        for dim, anchor in zip(RUBRIC, ANCHORS):
            hint = ("评审问题：" + anchor + "。未说明的内容视为缺失。无依据0分，仅有概述4分，"
                    "可复核但有缺口7分，完全可复现且没有遗漏10分。" if bounded else "")
            logits, key = choices(engine, "reviewer", sys, case + "\n" + hint + "请按" + dim + "打分，0最低10最高。",
                                  [str(i) + "分" for i in range(11)])
            calls.append(dict(role="reviewer", criterion=dim, call=key, retrieved=matches))
            scores.append(logits.index(max(logits)))
        return dict(outcome=outcome, case=case, scores=scores)

    graph = {"decision": ((), lambda: signal["decision"])}
    prev = "decision"
    if k:
        for turn in range(2):
            a, b = f"propose{turn}", f"test{turn}"
            graph[a] = ((prev,), propose if turn else lambda _: propose())
            graph[b] = ((a,), test)
            prev = b
            if not board.request(b, graph)["issues"]:
                break
    graph["review"] = ((prev,), review)
    verdict = board.request("review", graph)
    item = {"id": prediction["id"], "calls": calls, "trace": board.trace, "proposals": attempts,
            "actions_executed": 0, "human_approval_required": bool(k) or k is None, **verdict}
    pending = []
    if verdict["outcome"] in {"offline_checked", "monitor"}:
        focus = signal["report"]["focus"]
        notes = {"planner": "复核重点为" + focus + "，注意关键字段是否缺失。",
                 "collector": "重点复核" + focus + "，保留分项观测。",
                 "analyst": brief + "仅为历史模型假设，需独立验证。",
                 "reviewer": verdict["case"]}
        if attempts:
            notes.update(executor="未经上线验证的离线建议：" + attempts[-1]["draft"],
                         tester="同类建议须核对验收、回退、额外成本及业务风险。")
        for role, note in notes.items():
            pending.append(dict(sequence=seq, role=role, signature=query, case=note, scores=verdict["scores"]))
    return item, pending


def run(args):
    settings = verify(args.run)
    if settings["base"] != str(args.base.resolve()) or settings["encoder"] != str(args.encoder):
        raise ValueError("Use the original frozen models")
    if settings["history"] != "None":
        raise ValueError("Retrospective requires an isolated evaluation without prior predictions")
    folder = args.run / ("bounded_review" if args.bounded else "review")
    folder.mkdir(mode=0o700)
    library = Library(args.encoder)
    engine = Frozen(args.base, folder)
    reviewed, pending = [], []
    for seq, record in enumerate(rows(args.run / "full/predictions.jsonl")):
        item, cases = process(engine, library, record, seq, args.bounded)
        reviewed.append(item)
        pending.extend(cases)
        if (seq+1) % 15 == 0:
            print("review", seq+1, "batches", len(engine.cache), flush=True)
    write_lines(folder / "reviews.jsonl", reviewed)
    write_lines(folder / "pending.jsonl", pending)
    updates = library.commit(pending, folder / "archive")
    stats = {"outcomes": dict(Counter(r["outcome"] for r in reviewed)),
             "second_drafts": sum(len(r["proposals"]) > 1 for r in reviewed),
             "actions_executed": 0, "pending": len(pending), "updates": updates,
             "constraints": LIMITS if args.bounded else None,
             "rubric": RUBRIC, "criteria": CRITERIA, "review_sha256": checksum(Path(__file__))}
    save(folder / "summary.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--bounded", action="store_true", help="Use a fixed isolated replay budget and anchored review prompts")
    run(parser.parse_args())
