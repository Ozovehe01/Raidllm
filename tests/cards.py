"""Attention for several words in one job on a graphics card, against one job for each.
Without a card, one is imitated by the processor, which only comes close: a real card has to be exact.
usage: RAIDLLM_HOME=... python tests/cards.py [model]"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", message="The given buffer")
import torch
from raidllm import cards, fetch
from raidllm.model import Config, DT, Slice

path, card = fetch.prepare(sys.argv[1] if len(sys.argv) > 1 else "smollm2-1.7b"), cards.find()
if not card:
    os.environ["RAIDLLM_GPU"] = "pretend:4"; card = cards._look(); cards._found[:] = [card]
c, ctx = Config(path), 256
x = torch.randn(200, c.d, generator=torch.Generator().manual_seed(1)).to(DT)


def run(joint):
    """Three conversations side by side: whole blocks, words one by one, over the limit of 64, to the end."""
    card.joint = joint; m = Slice(path, 0, 2, ctx, torch.float32, lanes=3, card=card, fast=2); out = [m.forward(x[:100], 0), m.forward(x[:40], ctx)]
    for segs in ([(100, 1), (ctx + 40, 1)], [(101, 9), (ctx + 41, 30), (2 * ctx, 5)], [(110, 60)], [(170, 86), (ctx + 71, 16)]):
        out.append(m.forward(x[:sum(n for _, n in segs)], segs))
    return m, torch.cat(out).float()


(_, one), (m, many) = run(False), run(True)
far = float((one - many).norm() / one.norm()); print(f"{card.name}, {c.kvh} memories for {c.h} heads: one job for several words differs by {far:.5f} from one job each"); assert far < 0.03
same = cards._alike(Slice(path, 0, 1, 1024, torch.float32, card=card, fast=1)); print("with others exactly as alone:", same); assert same or card.pretend, "raidllm will use one job each"

# a model made of experts: the card works out those it has, everybody else's come from the processor
import clone
from raidllm import experts
clone.make(); path = fetch.folder(clone.NAME); c = Config(path)
x = torch.randn(200, c.d, generator=torch.Generator().manual_seed(1)).to(DT)
store = experts.Store(path, c); pool = experts.Local(store)
plain, there = (Slice(path, 0, 2, ctx, torch.float32, pool=pool, lanes=2, **k) for k in ({}, dict(card=card, fast=2)))
want = plain.forward(x[:100], 0).float(); real, asked = pool.work, []
pool.work = lambda l, y, jobs: (asked.append(len(jobs)), real(l, y, jobs))[1]
for what, most in (("all of them", 2 * c.experts), ("room for a few, which change", 20), ("none, all from the processor", 0)):
    there.shelf.most = most; there.shelf.have.clear(); asked.clear(); got = there.forward(x[:100], 0).float(); far = float((got - want).norm() / want.norm())
    print(f"experts on the card, {what}: {far:.5f} from the processor, {sum(asked)} worked out by it"); assert far < 0.03 and bool(asked) == (most == 0) and len(there.shelf.have) <= most
there.shelf.most = 2 * c.experts; one = torch.cat([there.forward(x[i:i + 1], i) for i in range(100, 110)]); there.forward(x[:100], 0); many = there.forward(x[100:110], 100)
print("ten words together as one by one:", float((one.float() - many.float()).norm() / one.float().norm())); assert torch.equal(one, many) or card.pretend
got = cards.trial(path, mixed=True); print("the test that decides whether a card is used:", "used" if got[0] else "not used", [round(1000 * t, 2) for t in got[1:]]); assert got[0]
store.ram.clear(); there.drop([0, 1]); assert not there.shelf.have
