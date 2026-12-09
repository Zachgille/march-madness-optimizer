<p align="center">
  <img src="docs/assets/Bracket_Banner.png" alt="Bracket Optimizer: pick the bracket most likely to win your pool" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/DuckDB-database-FFF000?logo=duckdb&logoColor=black" alt="DuckDB">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
</p>

# March Madness Bracket Optimizer

Which bracket gives you the best chance of winning **your** pool? This Python project estimates who wins each game of the NCAA men's basketball tournament, plays the tournament out 50,000 times, and then tests candidate brackets against a simulated pool of people like the ones you are competing with.

> [!IMPORTANT]
> **No data is included.** You supply the inputs: historical games from Kaggle (with your own Kaggle account), this year's bracket, and public pick rates. Betting odds and extra team stats are optional and also use your own accounts. Source data, trained models, and API keys are never stored in this repository.

I built this because the most likely bracket is usually not the best one to submit. A pool ranks you against everyone else, and if half the pool picked the same champion as you, getting it right does not set you apart. I wanted a tool that weighs how likely a pick is against how many other people made it.

## Table of Contents

- [Why the Most Likely Bracket Is Not Always Best](#why-the-most-likely-bracket-is-not-always-best)
- [Features](#features)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Settings](#settings)
- [Architecture](#architecture)
- [Model Results](#model-results)
- [FAQ](#faq)
- [Project Layout](#project-layout)
- [License](#license)

## Why the Most Likely Bracket Is Not Always Best

Picking the likelier team in every game gives you the most expected points. But if your champion wins and a third of the pool picked them too, you are one of many people tied for first.

Here is a stripped-down example where only the champion pick counts, in a pool of 25 people:

| Your champion pick | Chance to win the title | Share of the pool that picked them | Your chance of winning the pool |
| --- | ---: | ---: | ---: |
| The favorite | 25% | 40% | **2.5%** |
| An underdog | 12% | 5% | **6.9%** |

The underdog is half as likely to win the title, but picking them wins the pool **2.8 times as often**, because you would share first place with far fewer people. Small pools reward picking the favorite; large pools reward being different. The real evaluator works with whole brackets instead of one pick, but the effect is the same.

## Features

- **Team crosswalk.** Every data source spells team names differently. The crosswalk gives each team one ID across all sources and lists any names it cannot match.
- **Matchup features.** For every possible pair of teams in the field, it compares seeds, offense and defense ratings, tempo, strength of schedule, recent form, and shooting and rebounding stats.
- **Logistic model.** A simple, well-understood model trained on past tournament games, which gives the chance that each team wins each game.
- **Optional market blend.** Mixes in betting-market odds, which already reflect injuries and news the model cannot see.
- **Tournament simulation.** Plays the whole tournament 50,000 times by default to get each team's chance of reaching each round.
- **Candidate brackets.** Builds brackets in several styles, from safe (chalk) to contrarian.
- **Pool evaluation.** Plays each candidate against a simulated pool of your size and reports expected points, chance of finishing first, expected payout, and how much it overlaps with the field.

## Quick Start

### Prerequisites

- [Git](https://git-scm.com/downloads)
- [Python 3.11](https://www.python.org/downloads/)
- A [Kaggle](https://www.kaggle.com/) account. Open the March Machine Learning Mania competition for the season you want and accept its rules, then create an API token under **Settings → API**.

### 1. Get the code and install the packages

**Windows (PowerShell).** This is the setup I use.

```powershell
git clone https://github.com/Zachgille/march-madness-optimizer.git
cd march-madness-optimizer
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux**

```shell
git clone https://github.com/Zachgille/march-madness-optimizer.git
cd march-madness-optimizer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Create your settings file

Create a file named `.env` in the project folder. Every step reads its settings from here. Git ignores this file, so your keys stay on your computer.

```ini
SEASON=2026
KAGGLE_API_TOKEN=your-kaggle-token

# Use the same model name for every step.
INPUT_MODEL_VERSION=logistic_v1
OUTPUT_MODEL_VERSION=logistic_v1_blend
SIM_MODEL_VERSION=logistic_v1

# Your pool
POOL_SIZE=25
PAYOUTS=1:70,2:20,3:10
```

If you add betting odds later, set `SIM_MODEL_VERSION=logistic_v1_blend` so the simulation uses the blended odds. If you have an older Kaggle key instead of a token, set `KAGGLE_USERNAME` and `KAGGLE_KEY`. For a different year, change both `SEASON` and `KAGGLE_COMPETITION` (the default is `march-machine-learning-mania-2026`).

### 3. Add this year's bracket and public picks

Create a `manual` folder with two CSV files. Git ignores this folder too.

**`manual/2026_mens_bracket.csv`**, one row per team (68 in a full field):

```csv
season,region,seed_label,team_name,is_play_in,play_in_group,initial_slot
2026,East,1,Duke,false,,East-1
2026,East,16a,Team A,true,16,East-16
2026,East,16b,Team B,true,16,East-16
```

Use `11a` and `11b` (or `16a` and `16b`) for the two teams in a play-in game. `initial_slot` is a label for the team's first-round spot, such as `East-1`.

**`manual/public_picks_2026.csv`**, the share of public brackets that picked each team to advance in each round. You can copy these from a bracket site's "who picked whom" page.

```csv
season,source_name,round_num,team_name,pct_pick_to_advance
2026,yahoo,1,Duke,98.5%
2026,yahoo,6,Duke,22.1%
```

Percentages can be written as `22.1%`, `22.1`, or `0.221`.

## Usage

Run each step from the project folder, in this order. Each one reads what the step before it saved in the database at `data/march_madness.duckdb`.

```shell
# 1. Load data and match team names
python -m src.ingest.ingest_kaggle
python -m src.ingest.build_crosswalk
python -m src.ingest.ingest_bracket_manual
python -m src.ingest.ingest_public_picks

# 2. Build features and train the model
python -m src.features.build_team_game_features
python -m src.features.build_matchup_features
python -m src.models.train_logistic

# 3. Simulate and pick a bracket
python -m src.sim.simulate_tournament
python -m src.sim.generate_candidate_brackets
python -m src.sim.evaluate_pool
```

The last step prints a table that compares the candidate brackets. Look at **expected payout** and **chance of finishing first** together, not just expected points.

**If `build_crosswalk` lists unmatched team names,** add them to `manual/team_crosswalk_overrides.csv` (columns `source_name`, `alias_name`, `team_key`, `season`) and run it again before continuing.

**Optional extras**

| To add | Run after step 1 | Needs |
| --- | --- | --- |
| Current-season team stats | `python -m src.ingest.ingest_cbd` | `CBD_INPUT_CSV` (your own export) or `CBD_API_KEY` |
| Betting odds | `python -m src.ingest.ingest_odds`, then `python -m src.models.blend_market_model` after training | `ODDS_API_KEY` from [The Odds API](https://the-odds-api.com/) |

## Settings

All settings go in `.env`. The most useful ones:

| Setting | Default | What it does |
| --- | --- | --- |
| `SEASON` | `2026` | Which tournament year to use |
| `POOL_SIZE` | `25` | How many entries are in your pool, including you |
| `PAYOUTS` | `1:100` | Prize share by finishing place. `1:70,2:20,3:10` pays the top three |
| `SIM_N` | `50000` | How many times to simulate the tournament |
| `EVAL_N` | `5000` | How many simulated pools to test each bracket in |
| `CANDIDATE_COUNT` | `5` | How many candidate brackets to build |
| `OPP_PUBLIC_WEIGHT` / `OPP_TRUE_WEIGHT` | `0.75` / `0.25` | How much simulated opponents follow public picks versus the real odds |
| `BLEND_MARKET_WEIGHT` / `BLEND_MODEL_WEIGHT` | `0.70` / `0.30` | How much the blend trusts betting odds versus the model |
| `REGION_ORDER`, `FINAL_FOUR_PAIRINGS` | from the bracket | For example `FINAL_FOUR_PAIRINGS=East-West,South-Midwest` |
| `SIM_SEED`, `EVAL_RANDOM_SEED` | `20260317` | Fixed random seeds, so the same inputs give the same results |

Round scoring is 10, 20, 40, 80, 160, and 320 points, set in `POINTS_BY_ROUND` in the simulation files.

## Architecture

<p align="center">
  <img src="docs/assets/Bracket_Pipeline.png" alt="Bracket optimizer pipeline diagram" width="100%">
</p>

**Main parts**

- **Ingest** ([`src/ingest`](src/ingest)). One script per source: Kaggle history, your bracket, public picks, and the optional stats and odds feeds. The Kaggle, stats, and odds loaders record a fingerprint (SHA-256 hash) of the raw data they loaded, so you can tell exactly which data a run used.
- **Crosswalk** ([`build_crosswalk.py`](src/ingest/build_crosswalk.py)). Maps every source's team names to one ID.
- **Features** ([`src/features`](src/features)). Builds a stat snapshot for each team as of a given date, then the differences between every pair of teams.
- **Model** ([`train_logistic.py`](src/models/train_logistic.py), [`blend_market_model.py`](src/models/blend_market_model.py)). Trains the logistic model, scores the current field, and optionally blends with betting odds in log-odds space.
- **Simulation** ([`src/sim`](src/sim)). Simulates the tournament, builds candidate brackets, and evaluates them against simulated opponents.

Every step saves its results in one DuckDB file, so steps can be rerun on their own. The database has three layers: `raw` records what was loaded and when, `staging` holds cleaned data with shared team IDs, and `marts` holds the outputs (features, predictions, round odds, candidate brackets, and pool results). [`sql/schema.sql`](sql/schema.sql) describes every table.

Simulated opponents are drawn mostly from public pick rates (75% public, 25% real odds, plus a little random noise) in four styles: public, balanced, chalky, and contrarian. This matters because you are not competing against the real odds; you are competing against what other people picked.

The diagram is drawn from code in [`docs/assets/make_diagrams.py`](docs/assets/make_diagrams.py), and the banner in [`docs/assets/make_banner.py`](docs/assets/make_banner.py). Run either with Python and Matplotlib to redraw it.

## Model Results

The model was trained on **4,502** past tournament games and tested on **668** games from later seasons that it never saw during training.

| Measure | This model | Guessing 50% every game |
| --- | ---: | ---: |
| Log loss | **0.599** | 0.693 |
| Brier score | **0.206** | 0.250 |

Lower is better for both. They measure how close the predicted chances were to what happened. `train_logistic.py` saves these numbers to `models/<model name>_metrics.json` each time it trains.

## FAQ

**Does this come with any data?**
No. You download the history from Kaggle with your own account and enter this year's bracket and pick rates yourself.

**`ingest_kaggle` fails with a 403 or "you must accept the rules."**
Open the competition page on Kaggle while signed in and accept its rules, then run it again. Also check that `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` and `KAGGLE_KEY`) is set in `.env`.

**`build_crosswalk` says `staging.team_dim does not exist yet`.**
Run `python -m src.ingest.ingest_kaggle` first. It creates the team list the crosswalk builds on.

**The simulation says "No prediction rows found."**
The model name does not match between steps. Check that `SIM_MODEL_VERSION` in `.env` matches `INPUT_MODEL_VERSION` (or the blended `OUTPUT_MODEL_VERSION` if you ran the blend).

**`blend_market_model` says "No usable h2h market rows found."**
There are no betting odds loaded. Either run `ingest_odds` with an `ODDS_API_KEY`, or skip the blend and set `SIM_MODEL_VERSION` to your `INPUT_MODEL_VERSION`.

**The bracket step warns "Expected 68 rows."**
Your bracket CSV is missing teams. It will still run, but the simulation needs the full field to be accurate.

**Can I use this for the women's tournament?**
Not yet. The loaders read the men's Kaggle files.

## Project Layout

| Folder | What is in it |
| --- | --- |
| `src/ingest` | Loaders for each data source, and the team crosswalk |
| `src/features` | Team snapshots and matchup features |
| `src/models` | Model training and the market blend |
| `src/sim` | Tournament simulation, candidate brackets, and pool evaluation |
| `sql/schema.sql` | Every database table, with comments |
| `data`, `models`, `manual` | Your database, trained models, and CSV files (not in Git) |
| `docs/assets` | README images and the code that draws them |

## License

The code in this repository is released under the [MIT License](LICENSE).

The data you load is not covered by this license. Kaggle competition data, betting odds, and other sources each have their own terms. This project is for analysis and entertainment, not betting advice.
