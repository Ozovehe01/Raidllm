# raidllm

Run one language model across your own computers. Their memory is combined, so a
model too big for any one of them can run on all of them together. If one of them
disappears in the middle of an answer, the others carry on from the same word. That
includes the one that leads: another computer takes over.

Everyone in the group can ask at the same time, each on their own computer. Your
conversations stay on the computer you typed them on, and nobody else sees them.

![The chat page. The main computer was killed in the middle of this answer, and a mark shows the word where another one carried on.](docs/page.png)

## Set up

On **every** computer (Python 3.10 or newer):

```bash
pip install https://github.com/Ozovehe01/Raidllm/archive/refs/heads/main.zip
```

On Linux without an NVIDIA card, this first avoids a very large download:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Use

On the main computer, the one you will type on:

```bash
raidllm start
```

On each other computer, on the same network:

```bash
raidllm join
```

It finds the main computer by itself and asks for the 6-digit code shown there.
Then the main computer asks you to allow it:

- `y` lets it in and remembers it. Next time it connects without a code.
- `once` lets it in until the main computer stops.
- `n` refuses.

**The chat page** opens in your browser. If it does not, open the address printed in
the window. You can also do all of the above there: see the code, allow a computer,
choose a model. Or stay in the window: when every computer is listed, press Enter on
the main one and choose a model from the menu. The menu is worked out from the memory that is really free, and says
which models fit, roughly how fast they will be, and which would survive losing a
computer. The main computer downloads the model and passes it on to the others.

### The chat page

Every computer has its own page, for the person at it. When the main computer is lost, the
pages on the others stay open and their answers continue.

- **Only yours.** The page shows the conversations typed on this computer, and no others.
  There is nothing to set up and nothing to share.
- Answers with headings, tables, code and formulas; stop, continue, answer again.
- Edit a question or ask for another answer: old versions are kept, and you switch
  between them.
- Think first (Qwen3 models), and three levels of variety: exact, balanced, lively.
- Add text files by button, by dropping them on the page or by pasting a long text.
- Web pages, drawings and JavaScript written by the model run beside the chat, shut
  off from the internet, your files and the page.
- Search, pin, rename, save, delete; your own instructions for the model; light and
  dark; works on a small screen. `Ctrl K` finds or does anything.

And what you can only do here:

- **Word choices.** See how sure the model was of each word, and what else it
  considered. Pick another word, and it goes on from there as a new version.
- **The cable.** Beside every conversation runs a ribbon cable. Each wire is one layer
  of the model, in the colour of the computer that holds it. Where a computer left,
  its wires are cut and go on in the colour of whoever took them over, and a tag in
  the text marks the word, with how long the pause was. It is drawn from what really
  happened, and kept with the answer.
- **Your computers.** Who holds which layers, who has the live copies, and what would
  happen if any of them left now.

The page is served to its own computer only, at `127.0.0.1`. Other computers cannot
open it; they have their own.

### Many at once, or one at a time

By default everybody who asks gets an answer at the same time, up to eight. raidllm works out
how many fit without needing more computers or making the group easier to break. If all
places are taken, the page says how many questions are before yours.

The computer that leads can change this in its settings, with `/one` and `/many` in its
window, or with `raidllm start --one-at-a-time`. Then one person has the model and the others
wait for their turn.

Which is better? With SmolLM2 1.7B on three simulated computers of one test machine:

| Answers at the same time | Tokens a second, all together | For each |
|---|---|---|
| 1 | 6.5 | 6.5 |
| 2 | 8.3 | 4.2 |
| 4 | 15.7 | 3.9 |
| 8 | 29.3 | 3.7 |

A token is about three quarters of an English word.

So with eight people asking, the group gets over four times as much done, while each single
answer is written a little more than half as fast. When all eight ask in the same moment, the
last one waits 12 to 15 seconds for the first word, because every question has to be read first. Every answer has exactly the same words as if it had been alone.

If memory runs short because computers left, raidllm makes room for fewer answers before it
stops. Those that lost their place wait for a new one, and go on where they were.

### In the window

| Command | What it does |
|---|---|
| `/model` | choose another model |
| `/devices` | who holds what, and how well protected you are |
| `/code` | show the code again, to add a computer at any time |
| `/remove NAME` | forget a computer and disconnect it now |
| `/new` | start a new conversation |
| `/one`, `/many` | one person at a time, or everyone at once |
| `/quit` | stop |

On the other computers you can type:

| Command | What it does |
|---|---|
| `/here` | let this computer lead, even in the middle of an answer |
| `/devices` | who holds what |
| `/quit` | stop helping |

`/quit` on the main computer ends the session for everyone. If it is closed, crashes,
sleeps or loses its network instead, another computer takes over. When it is back, run
`raidllm start` there as usual: it joins as a helper, and `/here` takes the lead back.

What you type in a window is on the page of the same computer, and nowhere else.

`raidllm forget`, on another computer, makes it forget the main ones it knows.

If a computer is not found by itself, use the address shown on the main one:
`raidllm join 192.168.1.20:7420`. A firewall may ask for permission the first time.
The main computer has to be reachable (TCP port 7420, and UDP 7421 for finding it).
For others to take over from it, they must be allowed to receive connections as well.

## Bringing a class or a club together

Before anybody carries a laptop anywhere, `plan` works out whether the group's laptops
are enough, how many are missing, and how fast it would be:

```bash
raidllm plan qwen3-30b-experts --laptops 4x16
```

```bash
raidllm plan deepseek-v4.1-flash --laptops 45x16 --chats 20
```

`45x16` means 45 laptops with 16 GB. Write `5x32@60` for five with 32 GB that read 60 GB a
second. How fast a laptop reads its memory decides the speed, so let everyone measure
theirs and send you the result:

```bash
raidllm plan --measure
```

**raidllm can plan the DeepSeek models but not run them yet.** It runs the ones in the
table below. "All together" is what the laptops could do if they always had enough to do;
raidllm itself writes at most eight answers at a time.
The estimate was checked against eleven real laptops running a model of 975 billion
numbers ([Cascadia](https://arxiv.org/abs/2610.07219)): it came within 8% of their measured
speed. It says nothing about how long the first word takes after a long question.

## Models made of experts

Very large models are "mixtures of experts": each layer has many small parts, the experts,
and uses only a few of them for each word. That is why slow laptops can carry such a model
at all, and it is where to cut. One layer of DeepSeek V4.1 Flash takes 7.8 GB, too much for
many laptops, but one of its experts takes 20 MB, so any laptop can hold some.

raidllm runs its first model of this kind, Qwen3 30B: 30 billion numbers, of which it reads
3 billion for each word. It is cut in two ways at once:

- **Layers** as before: who works on them, one after another, and remembers the
  conversation.
- **Experts** separately, in groups of 16. An expert remembers nothing between two words, so
  any computer with a copy can do its work, for anybody, at any moment.

Every group of experts is kept on two computers. If a computer goes silent, the others that
have the copy do the work, at once, and new copies are made. A computer too weak for a whole
layer still helps, by holding experts. And if the experts do not all fit in memory, the ones
used least are read from disk: slower, but it runs, down to half of them in memory.

Copying takes a while when a group first uses a model. Until every expert is on two
computers, `/devices` and the page say who has to stay.

## Models

Compressed to about 5 bits per weight. Sizes include everything a computer needs to
take over from any other, the main one too.

| Model | On each disk | Download on the main computer |
|---|---|---|
| SmolLM2 1.7B | 1.4 GB | 3.4 GB |
| Qwen3 1.7B | 2.4 GB | 4.1 GB |
| Qwen3 4B | 4.0 GB | 8.0 GB |
| Qwen3 8B | 6.7 GB | 16.4 GB |
| Qwen3 14B | 11.0 GB | 29.5 GB |
| Qwen3 32B | 22.2 GB | 65.5 GB |
| Qwen3 30B with experts | about 12 GB with three computers, less with more; all 17.5 GB on the main one | 17.2 GB |

The download is compressed piece by piece and each piece is then deleted, so it
never needs that much disk at once. It can be interrupted and continues later.

## How it is kept private

- The 6-digit code is never used as a key. It goes through SPAKE2, where each
  attempt tests one guess and listening in gives nothing to work on later. Wrong
  codes cause growing delays and change the code; each code works once; and a person
  still has to say yes.
- Paired devices share a long random key. Every connection adds a fresh key exchange
  (X25519), and everything sent is encrypted and checked (ChaCha20-Poly1305).
- Devices also talk to each other directly, with a separate key for each pair.
- Keys are kept in `~/.raidllm`, readable only by you. There is no account and no
  server of ours. The internet is used only to download models, from Docker Hub.
- Anyone on the same network can see that a main computer is running, and its name.
- A computer that takes over is recognised because the main one introduced it. It gets
  a separate key for each of the others and never learns their own keys.
- The chat page needs a key that is part of the address printed in the window. Other
  web sites and other users of the computer cannot use it without that key. The page
  loads nothing from the internet, and text from the model is never treated as HTML.

### Your conversations

They are plain files in `~/.raidllm/my-chats` on the computer you typed them on, readable
only by your user. No other computer gets a copy, a title or a list. Others see only how many
answers are being written and how many wait.

- If your computer is lost, so are its conversations. You can save any of them as a file.
- When you ask something, only the computer that leads gets the text, over the encrypted
  connection, in memory. Its page and its window do not show it, and it is not written to disk.
- The computers that could take over get no words, only fingerprints that say which part of
  the memory belongs to which conversation. If the leader is lost, your own computer asks
  the next one, and the answer goes on.
- A computer let in with `once` writes no conversations to disk at all.
- Conversations from versions 0.5 and 0.6 are not shown any more. Their files were left
  where they were, in `~/.raidllm/chats`.

**What this cannot hide.** To answer a question, computers have to work on it. The one that
leads has the words in memory while it answers and for up to ten minutes after, and the one
with the first layers gets numbers that stand for single words. Even in the middle of a
model, researchers
[recovered 88% of the words](https://www.alphaxiv.org/abs/2503.09022) from such numbers.
raidllm never shows or stores them, but someone who changes the program on their computer
could read along. The memory of the running conversation is also copied to a hidden file on
its neighbours' disks, not encrypted, and removed with the session. So this protects you
from curious eyes. It does not protect you from a determined member of the group. On your
own computer, your login and your disk encryption have to protect your conversations.
Compute with people you trust, and keep real secrets for a model that fits on your own
computer alone.

## How it survives a loss

Each computer holds some layers of the model, and the memory of the conversation for
those layers. That memory is copied in the background to exactly the neighbours
that would take over, which also have the weights on disk. When a computer goes
silent they load the layers, use the copied memory, and the answer continues. If
the neighbours have no room, the layers are split again and the conversation is read
again, which takes longer. If the model no longer fits at all, the answer waits until
a computer returns. Computers that come back, or join late, are added while it runs.

**The main computer** is special in only a few ways: it has the text of the running
answers, the list of who holds what, and the first and last step of the model. The others
have a live copy of the last two, and each person's own computer has the text, so leading is
a role that can move. When the main one goes silent the others all go through the same list in the
same order, so they agree on the next one without a vote. They keep their layers and
memory while doing so, and the unfinished answer continues on the page of whoever asked.

If the network splits, both halves may carry on. When they meet again the half with
more computers keeps the lead, and the other joins it. Conversations are not affected: they
were never anywhere but on their own computers.

Chance does not get in the way. When an answer may vary, the dice for each word are
worked out from the answer's own number and the position of the word. Every computer
rolls the same, so the one that takes over carries on as the lost one would have.

The same copying is used between healthy computers to move layers and even out the
load, for example after a loss.

## Limits

- New computers can only be paired while the original main computer is there.
- Pressing `/quit` or Ctrl+C on the main computer ends the session; nobody takes over.
- A computer only offers to take over if leading fits in its memory: 1.5 to 1.8 GB
  for the Qwen3 models. If none has the room, the main computer has to stay on.
- Right after work has moved between computers, the copies take a moment to fill. A
  loss in that moment still loses no text, but the conversation has to be reread.
- It computes on the processor only, not on graphics cards.
- Reading a long text is slower than with uncompressed weights.
- With an expert model, a loss before the first copies are finished can leave holes. The
  answer then waits until that computer is back.
- Text only: no pictures, no PDFs, no search on the web.
- With several answers at once, the trick that makes a single answer faster (a small model
  guesses the next words) is off.
- What the main computer itself had asked stops when it is lost. `Continue` finishes it later.
- Balanced and lively answers are somewhat slower than exact ones, because the small
  model guesses the next words right less often.
- The page remembers which words the model was unsure of, not whether it was right. A
  model can be sure and wrong.
- Tested with SmolLM2 1.7B, Qwen3 8B and Qwen3 30B with experts, as separate processes on
  one Linux machine.
  Takeovers were also tested with a separate virtual network for each. The other
  models are checked against their published files but were not run. Not yet tested
  on Windows, on a Mac or over real Wi-Fi.

## Tests

```bash
python tests/netcheck.py
```

```bash
python tests/layout.py
```

```bash
python tests/plan.py
```

```bash
RAIDLLM_HOME=~/.raidllm python tests/cluster.py kill
```

```bash
RAIDLLM_HOME=~/.raidllm python tests/takeover.py main
```

```bash
RAIDLLM_HOME=~/.raidllm python tests/page.py lost
```

```bash
RAIDLLM_HOME=~/.raidllm python tests/page.py many
```

```bash
RAIDLLM_HOME=~/.raidllm python tests/page.py own
```

The tests for expert models use a small stand-in, made from SmolLM2 135M:

```bash
RAIDLLM_HOME=~/.raidllm python tests/clone.py
```

```bash
RAIDLLM_HOME=~/.raidllm python tests/experts.py whole
```

## Credits and license

Made by Abdulrahman Musa and Claude. Free to use, change and share under the
[MIT License](LICENSE). The page uses the typefaces B612 (The B612 Project Authors) and
Atkinson Hyperlegible Mono (Braille Institute), both under the
[SIL Open Font License](raidllm/page/fonts).
