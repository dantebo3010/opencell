# Contributing

Thank you for helping. This project is small, so a clear issue or a small pull request is the best way in.

## Find something to work on

- [Good first issues](https://github.com/healthlabstech/opencell/contribute) need no special hardware.
- The biggest gap: [running all 13 CellGemma datasets](https://github.com/healthlabstech/opencell/issues?q=is%3Aissue+is%3Aopen+label%3A%22area%3A+data%22).
- Comment on an issue before you start, so two people do not build the same thing. For anything large, agree the approach there first.

## Ways to help

- **Report a bug.** Use the bug template. Say what you did, what you expected and what happened, and include the browser or server log if you have one.
- **Suggest a feature.** Use the feature template and describe the problem first.
- **Improve the words.** The interface should be understood by someone new to biology. If a sentence is hard to follow, fix it.
- **Add a test.** Especially for the server and gateway.

## Where things are

- ["How it fits together"](README.md#how-it-fits-together) in the README is the short map.
- [docs/CODEMAP.md](docs/CODEMAP.md) lists what each top-level file in `src/`, `server/`, and `gateway/` does (and what it talks to).

## Set up

```bash
git clone https://github.com/<your-account>/opencell   # your fork
cd opencell
nvm use                # Node 24, see .nvmrc
npm install
npm run dev            # http://localhost:4330
```

The interface needs a CellGemma server to run live predictions. See [docs/CONNECT.md](docs/CONNECT.md). The Simulations, Benchmarks and Privacy pages need nothing.

For the Python parts:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r gateway/requirements.txt
python -m pytest gateway/tests
# the server tests need PyTorch only for the live ones:
pip install -r server/requirements.txt
cd server && python -m pytest -m "not live and not network"
```

## How we work

- Fork, branch from `main` (`fix/queue-position`, `feat/share-link`), and open a pull request against `main`.
- Commit messages: one short line saying what changes for the user or developer, then why, if it is not obvious.
- A pull request needs green CI and a maintainer's review. We squash on merge.
- Pages other than the landing page and the CellGemma guide are generated: edit `scripts/build-pages.mjs`, then run `node scripts/build-pages.mjs` and commit the output.
- Page titles, descriptions and link-preview cards are in `scripts/seo.mjs`. After changing one, run `node scripts/build-pages.mjs` (and `node scripts/build-og.mjs` for a card). The landing page and the guide are edited by hand to match; `npm test` tells you what is out of step.
- No GPU? The interface tests use stand-in servers, so most work needs none.

## Releases

Maintainers move the `Unreleased` notes in [CHANGELOG.md](CHANGELOG.md) under a new version, tag it `vX.Y.Z` and publish a GitHub release.

## Before you open a pull request

```bash
npm test                              # page logic (vitest)
npx playwright test --project=desktop # browser tests with stand-in servers
python -m pytest gateway/tests
```

- Keep a change focused. One idea per pull request.
- Add or update a test for behaviour you change.
- Do not add a runtime dependency without saying why.
- Write for people. Plain words, short sentences. No claims that a prediction is true or that the tool is certified or compliant.
- Never commit keys, tokens or real user data.

## Pull request checklist

The template asks for: what changed, why, how you checked it, and screenshots for anything visual.

## Licence

By contributing you agree that your work is licensed under the Apache License 2.0, the same as the project.
