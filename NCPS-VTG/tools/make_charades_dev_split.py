"""Create strictly video-disjoint Charades train_sub (90%) and dev_rf (10%) splits."""
import json
import random
from collections import defaultdict
from pathlib import Path

def norm_q(s: str) -> str:
    return " ".join(s.strip().lower().split())

def main():
    root = Path("data/charades")
    src = root / "charades_sta_train_tvr_format.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Group by vid (video-level 90/10 split with fixed seed)
    vids = sorted({r["vid"] for r in rows})
    rng = random.Random(2026)
    rng.shuffle(vids)
    n_dev = max(1, int(round(len(vids) * 0.10)))
    dev_vids = set(vids[:n_dev])
    train_vids = set(vids[n_dev:])
    assert len(dev_vids & train_vids) == 0

    train_sub = [r for r in rows if r["vid"] in train_vids]
    dev_pos_raw = [r for r in rows if r["vid"] in dev_vids and float(r["duration"]) >= 5.0]

    # Build known positive vids inside dev to avoid false negatives in dev_rf
    q2dev_vids = defaultdict(set)
    vid2dur = {}
    for r in dev_pos_raw:
        q2dev_vids[norm_q(r["query"])].add(r["vid"])
        vid2dur[r["vid"]] = r["duration"]

    dev_vid_list = sorted(vid2dur.keys())
    dev_rf = []
    for r in dev_pos_raw:
        pos_row = dict(r)
        pos_row["no_answer"] = False
        dev_rf.append(pos_row)

        # Pair the exact same query with a verified non-positive video inside dev_vids
        forbidden = q2dev_vids[norm_q(r["query"])] | {r["vid"]}
        cands = [v for v in dev_vid_list if v not in forbidden]
        neg_vid = rng.choice(cands)
        neg_row = {
            "qid": r["qid"],
            "query": r["query"],
            "duration": vid2dur[neg_vid],
            "vid": neg_vid,
            "relevant_windows": [[0.0, 0.001]],
            "no_answer": True,
        }
        dev_rf.append(neg_row)

    out_tr = root / "charades_sta_train_sub.jsonl"
    out_dev = root / "charades_sta_dev_rf.jsonl"
    out_tr.write_text("\n".join(json.dumps(r) for r in train_sub) + "\n", encoding="utf-8")
    out_dev.write_text("\n".join(json.dumps(r) for r in dev_rf) + "\n", encoding="utf-8")
    print(f"Created {out_tr}: {len(train_sub)} rows ({len(train_vids)} vids)")
    print(f"Created {out_dev}: {len(dev_rf)} rows ({len(dev_pos_raw)} pos + {len(dev_pos_raw)} neg, {len(dev_vid_list)} vids, 0 overlap with train_sub)")

if __name__ == "__main__":
    main()
