# blackbird-vio

**Work in progress.** We're building a tactical search-and-pursuit drone — short-to-medium
range, low/medium altitude relative to the ground surface, indoor or outdoor, needing
nothing more than a free flight corridor. It doesn't interact with its environment
(can't open a door, land somewhere non-trivial, etc.). This repo is the current stage
of that build; what "current" specifically means keeps changing — the full picture is
in the [paper](https://arxiv.org/abs/2608.20891).

## Map of this repo

```
blackbird-vio/
└── src/       the running code — whatever's currently built
```

The research notes behind the code are kept private; the formal write-up is the
[paper](https://arxiv.org/abs/2608.20891).

## Getting started

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Then see **[src/README.md](src/README.md)** for what's currently in `src/` and how to run it.

## Going deeper

| Question | Where |
|---|---|
| What's actually in `src/` right now, and how do I run it? | [src/README.md](src/README.md) |
| What's the current formal write-up? | [arXiv:2608.20891](https://arxiv.org/abs/2608.20891) |

## License

MIT — see [LICENSE](LICENSE).
