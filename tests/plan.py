"""Is the planner right? Against sizes and speeds that others have published, and its own rules.

  python tests/plan.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from raidllm import plan

def near(what, got, want, off):
    print(f"  {what}: {got:.4g}, published {want:.4g} ({got / want - 1:+.0%})"); assert abs(got / want - 1) <= off, what

# DeepSeek V4.1 Flash: 552 billion numbers, 196 billion in the table, about 510 GB to download
m = plan.giant("deepseek-v4.1-flash"); e = m["L"] * (m["experts"] + 1) * 3 * m["d"] * m["ff"]
print("DeepSeek V4.1 Flash"); near("numbers in the experts, below the total (billion)", e / 1e9, 552, .02)
near("size of the download (GB)", (plan.need(m, 0, 0) + m["lookup"]) / 1e9, 510, .02)
near("table: 2 modules x 3 orders x 8 heads x 2^24 rows x 256 (billion)", 2 * 3 * 8 * 2 ** 24 * 256 / 1e9, 196, .06)

f = plan.giant("deepseek-v4-flash"); one = f["experts"] * f["L"] * 3 * f["d"] * f["ff"]
print("DeepSeek V4 Flash"); near("numbers (billion)", (f["total"] + f["L"] * 2e6) / 1e9, 284, .03); near("read for each word (billion)", f["active"] / 1e9, 13, .15)
near("published files without the part for guessing (GB)", plan.need(f, 0, 0) / 1e9, 156.03, .01)

q = plan.giant("qwen3-30b-experts"); print("Qwen3 30B with experts"); near("numbers (billion)", q["total"] / 1e9, 30.5, .02); near("read for each word (billion)", q["active"] / 1e9, 3.3, .08)
near("published 4-bit files (GB)", plan.need(q, 0, 0) / 1e9, 17.18, .02)

# Cascadia (arXiv 2610.07219): Inkling, 975 billion numbers, on eleven laptops with 64 GB over gigabit cable.
# 27.1 GB are read per token: 17.3 of experts (its dense layers counted as such), 9.83 of the rest. How fast its
# laptops read is taken from their speed with 2 chats, too few to share work; the other rows are then predictions.
ink = dict(L=66, d=6144, ff=3072, experts=256, used=6, total=975e9, active=0, lookup=0, x=16.76e9 / (64 * 8 * 3 * 6144 * 3072), r=1, kv=0)
ink["active"] = 66 * 7 * 3 * 6144 * 3072 + 27.1e9 - 66 * 7 * 3 * 6144 * 3072 * ink["x"]
eleven = lambda bw: [plan.Laptop(64, bw) for _ in range(11)]
rows = [[[i // 6, 256]] for i in range(66)]      # as they placed it: six whole layers on each
bw = min(range(20, 200), key=lambda b: abs(plan.pace(ink, eleven(b), rows, "cable")[0] - 4.53 / 2))
one, everyone = plan.pace(ink, eleven(bw), rows, "cable")
print(f"Inkling on eleven laptops (reading {bw} GB a second)")
near("tokens a second for all, 4 chats", 4 * one, 9.16, .1); near("8 chats", 8 * one, 18.60, .1); near("11 chats, every laptop busy", everyone, 23.28, .1)

print("Its own rules")
for words, chats in (("38x16", 1), ("45x16", 20), ("8x64 10x16", 5), ("20x32@60", 3)):
    g = plan.laptops(words.split()); j = plan.judge(m, g, chats, 32768, "cable"); hold = [0.0] * len(g); ex = 3 * m["d"] * m["ff"] * m["x"]
    assert j["fits"], words; alone = (j["need"] - m["L"] * m["experts"] * ex) / m["L"]
    for row in j["layers"]:
        assert sum(n for _, n in row) == m["experts"]; hold[row[0][0]] += alone
        for i, n in row: hold[i] += n * ex
    assert all(h <= p.room * 1.0001 for h, p in zip(hold, g)) and abs(sum(hold) / j["need"] - 1) < 1e-6
    print(f"  {words}: every expert has one place, nobody holds more than they lend")
g = plan.laptops(["30x16"]); k, like = plan.more(m, g, 1, 32768, lambda g: dict(f=plan.place(m, g, 1, 32768))["f"])
assert plan.place(m, g + [like] * k, 1, 32768) and not plan.place(m, g + [like] * (k - 1), 1, 32768); print(f"  30x16 needs {k} more, and {k - 1} would not do")
print("PASSED")
