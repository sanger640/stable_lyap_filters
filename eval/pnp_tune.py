"""PNP5 clearance tuning (results/pnp/pnp_protocol.json, tasks.tunable): per configuration, the expert at 1x noise on dev
seeds 80000-80199 ONLY over a grid of clearances; chosen = the grid value whose side-effect failure rate is inside 5-40% with
success >= 60%, nearest to the middle of the band (20%). Writes results/pnp/clearance.json (read by pnp_task.clearance).

usage: python3 eval/pnp_tune.py sweep <config> <n> <mm> [<mm> ...]     (dev seeds 80000..80000+n, appended to tune_log.jsonl)
       python3 eval/pnp_tune.py choose <A_mm> <B_mm> <C_mm> <D_mm> <E_mm>   (200 dev seeds each at 1x and 2x -> clearance.json)"""
import datetime
import json
import sys

import pnp_task as P

DEV0, DEV_N = 80000, 200


def now():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def rate(config, mm, n, noise=1.0):
    assert n <= DEV_N
    return P.summary(P.pool_map(P.episode_job, [(config, s, noise, mm) for s in range(DEV0, DEV0 + n)]))


def main():
    cmd = sys.argv[1]; P.OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "sweep":
        config, n = sys.argv[2], int(sys.argv[3])
        for mm in map(float, sys.argv[4:]):
            row = {"time": now(), "config": config, "clear_mm": mm, "side_mm": 1000 * P.SIDE, "noise": 1.0, **rate(config, mm, n)}
            with open(P.OUT / "tune_log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    elif cmd == "choose":
        out = {"protocol": "results/pnp/pnp_protocol.json", "time": now(), "dev_seeds": [DEV0, DEV0 + DEV_N - 1], "side_mm": 1000 * P.SIDE,
               "chosen_mm": {}, "dev_1x": {}, "dev_2x": {}, "in_band": {}}
        for config, mm in zip(P.CONFIGS, map(float, sys.argv[2:7])):
            r1, r2 = rate(config, mm, DEV_N), rate(config, mm, DEV_N, 2.0)
            out["chosen_mm"][config] = mm; out["dev_1x"][config] = r1; out["dev_2x"][config] = r2
            out["in_band"][config] = bool(0.05 <= r1["fail"] <= 0.40 and r1["success"] >= 0.60)
            print(now(), config, mm, json.dumps(r1), flush=True)
        (P.OUT / "clearance.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
