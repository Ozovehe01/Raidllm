# raidllm

Run one language model across your own computers. Their memory is combined, so a
model too big for any one of them can run on all of them together. If one of them
disappears in the middle of an answer, the others carry on from the same word. That
includes the one you are typing on: another computer takes over and finishes.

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

Every computer has the page, and all of them show the same conversations, live. Ask
on one and read on another. When the main computer is lost, the page on the computer
beside you stays open and the answer continues in it.

- Answers with headings, tables, code and formulas; stop, continue, answer again.
- Edit a question or ask for another answer: old versions are kept, and you switch
  between them.
- Think first (Qwen3 models), and three levels of variety: exact, balanced, lively.
- Add text files by button, by dropping them on the page or by pasting a long text.
- Web pages, drawings and JavaScript written by the model run beside the chat, shut
  off from the internet, your files and the page.
- Search, pin, rename, save, delete; instructions for every conversation; light and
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

### In the window

| Command | What it does |
|---|---|
| `/model` | choose another model |
| `/devices` | who holds what, and how well protected you are |
| `/code` | show the code again, to add a computer at any time |
| `/remove NAME` | forget a computer and disconnect it now |
| `/new` | start a new conversation |
| `/quit` | stop |

On the other computers you can type:

| Command | What it does |
|---|---|
| `/here` | move the chat to this computer, even in the middle of an answer |
| `/devices` | who holds what |
| `/quit` | stop helping |

`/quit` on the main computer ends the session for everyone. If it is closed, crashes,
sleeps or loses its network instead, another computer takes over. When it is back, run
`raidllm start` there as usual: it joins as a helper, and `/here` takes the chat back.

`raidllm forget`, on another computer, makes it forget the main ones it knows.

If a computer is not found by itself, use the address shown on the main one:
`raidllm join 192.168.1.20:7420`. A firewall may ask for permission the first time.
The main computer has to be reachable (TCP port 7420, and UDP 7421 for finding it).
For others to take over from it, they must be allowed to receive connections as well.

## Bringing a class or a club together

Before anybody carries a laptop anywhere, `plan` works out whether the group's laptops
are enough, how many are missing, and how fast it would be:

```bash
raidllm plan deepseek-v4.1-flash --laptops 45x16 --chats 20
```

`45x16` means 45 laptops with 16 GB. Write `5x32@60` for five with 32 GB that read 60 GB a
second. How fast a laptop reads its memory decides the speed, so let everyone measure
theirs and send you the result:

```bash
raidllm plan --measure
```

Very large models are "mixtures of experts": they read only a few percent of themselves
for each word. That is why slow laptops can carry them at all, and it is where to cut. One
layer of DeepSeek V4.1 Flash takes 7.8 GB, too much for many laptops, but one of its
experts takes 20 MB, so any laptop can hold some.

**raidllm can plan these models but not run them yet.** It runs the ones in the table below.
The estimate was checked against eleven real laptops running a model of 975 billion
numbers ([Cascadia](https://arxiv.org/abs/2610.07219)): it came within 8% of their measured
speed. It says nothing about how long the first word takes after a long question.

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
- **Conversations are not private between paired computers.** There are no separate
  accounts: whoever uses a paired computer sees all of them, and may change and delete
  them. This is meant for the computers of one person, or of people who share
  everything. Every computer you let in keeps a copy on its disk, in
  `~/.raidllm/chats`, readable only by its user but not encrypted. Only let in
  computers you trust. One let in with `once` keeps them in memory only.
- Deleting a conversation deletes it on every paired computer, on those that are off as
  soon as they connect again. A computer you remove keeps what it already had.
- The chat page needs a key that is part of the address printed in the window. Other
  web sites and other users of the computer cannot use it without that key. The page
  loads nothing from the internet, and text from the model is never treated as HTML.

## How it survives a loss

Each computer holds some layers of the model, and the memory of the conversation for
those layers. That memory is copied in the background to exactly the neighbours
that would take over, which also have the weights on disk. When a computer goes
silent they load the layers, use the copied memory, and the answer continues. If
the neighbours have no room, the layers are split again and the conversation is read
again, which takes longer. If the model no longer fits at all, the answer waits until
a computer returns. Computers that come back, or join late, are added while it runs.

**The main computer** is special in only a few ways: it has the text of the
conversation, the list of who holds what, and the first and last step of the model.
Every other computer keeps a live copy of all three, so leading is a role that can
move. When the main one goes silent the others all go through the same list in the
same order, so they agree on the next one without a vote. They keep their layers and
memory while doing so, and the unfinished answer continues on the new one's screen.

If the network splits, both halves may carry on. When they meet again the half with
more computers keeps the chat, and the other joins it. Conversations are kept as trees
to which messages are only ever added, so whatever both halves wrote is merged and
nothing is lost.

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
- Text only: no pictures, no PDFs, no search on the web. One answer is written at a
  time; other questions wait for their turn.
- Balanced and lively answers are somewhat slower than exact ones, because the small
  model guesses the next words right less often.
- The page remembers which words the model was unsure of, not whether it was right. A
  model can be sure and wrong.
- Tested with SmolLM2 1.7B and Qwen3 8B, as separate processes on one Linux machine.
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

## Credits and license

Made by Abdulrahman Musa and Claude. Free to use, change and share under the
[MIT License](LICENSE). The page uses the typefaces B612 (The B612 Project Authors) and
Atkinson Hyperlegible Mono (Braille Institute), both under the
[SIL Open Font License](raidllm/page/fonts).
