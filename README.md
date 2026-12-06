# OraclePitch

OraclePitch is a computer program that studies football matches and tells you how likely different things are to happen in them. It does this every day without anyone pressing a button, and it shows its answers on a simple web page.

This document explains everything the project contains and how it works. It uses plain words and no technical terms, so anyone can follow it.

---

## The Big Idea

A friend who loves football and has a huge notebook. Every time two teams are about to play, he opens the notebook and asks himself some questions:

- How have these two teams played over the last few months?
- Is one of them much stronger than the other?
- Does one of them play much better at home than away?
- Are any important players hurt?

After thinking about all of this, he does not say "Team A will win." He says something more honest, like "I think Team A has about a 55 out of 100 chance to win, a 25 out of 100 chance to draw, and a 20 out of 100 chance to lose."

OraclePitch is that friend. The only difference is that it is a program, it never gets tired, and it can go through thousands of old matches in a few seconds.

An important point: OraclePitch never says "this will definitely happen." Football is full of surprises, so it only talks in chances.

---

## Which Leagues Does It Cover?

It covers six leagues:

- The English Premier League
- La Liga in Spain
- The Bundesliga in Germany
- Serie A in Italy
- Ligue 1 in France
- The Saudi Pro League in Saudi Arabia

It does not cover the Champions League.

---

## What Does It Tell You About Each Match?

For every upcoming match, the page shows several kinds of information.

### 1. Chances that the robot calculated itself

These are real guesses made by the program:

- **Who wins:** the chance for a home win, a draw, and an away win.
- **Safer choices:** for example, "the home team wins or the game is a draw." These cover two of the three results, so the chance is higher.
- **Both teams score:** the chance that each team scores at least one goal.
- **Total goals in the match:** the chance of many goals or few goals. For example, the chance that there are more than 2 goals, or fewer than 4.
- **Goals by a single team:** for example, the chance that one team scores at least 2 goals.

### 2. Form notes from the past

Next to the guesses, the page also shows notes for corners, shots, shots on target, and cards. They look like this: `9/10`.

That means: "In the last 10 games, this happened 9 times."

These notes are not guesses made by the robot. They are simply facts from history, and the page labels them clearly so that nobody mixes them up with real predictions. Each note is also marked as being about one team or about the whole match, so it is always clear what it counts.

The lines in these notes are chosen to fit each match. The robot looks at how many corners (or shots, or cards) it expects, and picks a line near that number. It does not use one fixed line for every match.

### 3. A combo builder

For each match, the robot builds a bundle of several things that could all happen in that one match, and tells you how likely it is that all of them happen together. This part is explained in detail further down.

### 4. A full list at the bottom

At the very bottom of each match, the page lists all the markets the robot can price, including handicaps, which are a way of giving one team a head start in the numbers. Handicaps are shown only here and are never used inside the combo builder.

---

## How the Robot Thinks, Step by Step

### Step 1: Reading old matches

The robot keeps a large collection of past results for every league. For each match, it has the score, and when available, the number of shots, shots on target, corners, cards, and the odds that bookmakers gave before the game.

Everything the robot knows comes from this collection. If something is not in the collection, the robot does not make it up.

### Step 2: Giving every team a strength score

Each team gets a number that says how strong it is, a little like the power level of a character in a video game. The score is built carefully so that it is fair.

- **Recent games count more.** A match from last week matters more than a match from last year. The robot treats a match as being worth half as much once it is about 150 days old, and half again after another 150 days, and so on.
- **Home and away are separate.** Some teams are very strong in their own stadium and weak when they travel. The robot keeps a separate score for each.
- **The opponent matters.** Beating the best team in the league says much more about you than beating the worst team. The robot takes this into account when it reads each result.
- **The robot does not get carried away.** If a team wins three games in a row, a careless program might say that they are now the best team in the world. OraclePitch pulls every score back toward the league average, especially for teams that have played few games. This way, three lucky games cannot completely change the picture.

### Step 3: Using two outside sources of team strength

On top of its own scores, the robot uses two public sources.

- **ClubElo** is a free public list that ranks football clubs from strongest to weakest. Every club has a number, and the number goes up when the club wins and down when it loses. If a club is not on the list, the robot builds its own list of the same kind by replaying the match history, and uses that instead.
- **Expected goals, often written as xG,** measures how many goals a team should have scored based on the quality of the chances it created. If a team creates many great chances but is unlucky and scores nothing, the plain score says they were bad, but expected goals says they were good. This is often a fairer way to judge a team. The robot uses expected goals where it is available, and plain goals everywhere else.

These two lists are refreshed once a week, every Monday.

### Step 4: Checking for injured players

For the Premier League, the robot checks the free official Fantasy Premier League data to see which players are unavailable. If important players are missing, it lowers that team's chances a little.

For the other five leagues, there is no injury information yet, so the robot does nothing. It treats those teams as if nobody is injured. This is on purpose: when the information is missing, the robot does not invent an injury effect.

### Step 5: Guessing the goals

Now the robot works out how many goals each team is likely to score. It combines several things:

- Expected goals from the team's recent games, which count for 60 percent.
- Real goals from the team's recent games, which count for 40 percent.
- The gap in strength between the two teams, using both ClubElo (35 percent) and the robot's own team scores (65 percent).

From this, it makes a guess for the home team's goals and a guess for the away team's goals. Then it writes out every possible final score, such as 0-0, 1-0, 2-1, 3-3, and gives each score its own chance. It also makes a small fix for low scores like 0-0 and 1-1, because in real football these happen a little more often than a simple formula expects.

Once it has the chance of every possible score, everything else is simple arithmetic. If you want to know the chance of a home win, you add up the chances of all the scores where the home team has more goals. If you want to know the chance of both teams scoring, you add up all the scores where both numbers are above zero. And so on for every goal-based market on the page.

The robot is also careful not to be too confident about the total number of goals. It checked many old matches and found that its total-goals guesses were a bit too extreme, so it pulls them 40 percent of the way back toward the normal number of goals in that league. This made its guesses more accurate in testing.

### Step 6: Playing each match thousands of times in its head

Goals are only part of the story. For corners, shots, shots on target, and cards, the robot runs a pretend version of the match. By default, it plays each match 12,000 times.

In each pretend match, it picks a number of goals, shots, corners, and cards. It does not pick them independently, because in real life these things are connected. A match with many shots usually has many corners. A match with many fouls usually has many cards. The robot measured how strongly these things move together in past matches, and the pretend matches follow the same patterns.

After 12,000 pretend matches, the robot can count. For example, if a certain bundle of events happened in 7,200 of the 12,000 pretend matches, the chance of that bundle is 60 percent.

This is important for the combo builder, and it is explained next.

The robot also notices that the same team behaves differently against different opponents. A weak team facing a much stronger team usually does not get as many shots as its normal average says. In some leagues, the effect goes the other way. So for every league and every kind of statistic, the robot looks at the recent past and learns a small adjustment based on how uneven the match is. It only learns this from matches played before the date it is predicting, and it will not make a big adjustment unless it has enough matches to learn from.

### Step 7: Building combo bundles

A combo bundle is a group of 2 to 5 things that could happen in the same match. The robot checks how likely it is that every single one of them happens.

For example, a bundle could be:

- The stronger team wins or draws.
- The stronger team scores.
- There are fewer than 5 goals.
- The weaker team has at least 2 shots on target.

The key point is how the robot calculates the chance of the bundle. A careless way would be to multiply the individual chances together. That is wrong, because things in the same match are connected. If the stronger team wins, it probably also scores. Multiplying would count that twice and give the wrong answer.

Instead, the robot looks at its 12,000 pretend matches and counts how many of them had all of the events at the same time. This gives the true chance of the whole bundle.

The robot also follows strict rules when it builds a bundle:

- It never uses two events that cover the same slot. For example, it will never put "fewer than 4.5 goals" and "fewer than 6.5 goals" together, or "win" and "win or draw."
- It never uses events that fight each other.
- It will not add a pointless extra event. Each event in a bundle must actually change the result. If an event is almost certain anyway, it does not belong there.
- Events that come from the past, like corners and cards, need at least 8 games of history and at least a 70 percent hit rate before they are allowed in.
- It does not stop at a good bundle. It tries every allowed combination, which is a few hundred, and picks the one with the highest chance of all events happening, as long as the combined price is not too low to be interesting.

The page shows a main bundle and a safer bundle that has fewer parts.

One more honest note: the robot does not know real bookmaker prices for every part of a bundle, so it cannot say whether a bundle is good value. It can only say how likely the bundle is to happen. It is built to find likely bundles, not to find bargains.

### Step 8: A page for the best bundles of the day

On top of the single-match bundles, the robot also builds bundles that mix 2 or 3 different matches. Each match inside must contribute at least 2 events. The combined price of the whole bundle must not be too low, and there is no upper limit.

Since different matches do not affect each other, the chance of the full bundle is the chance of each match's part multiplied together. Inside one match, the robot still uses the pretend matches to get the true chance.

The robot has three protections against making a bundle look better than it is:

- Every event inside a match must matter.
- Every match must matter. If removing a match barely changes the chance, then that match was added only for show, and the robot will not allow it.
- The same match is only allowed to appear in a limited number of the bundles on the page, so one surprise result cannot ruin the whole list.

If two bundles are almost equally likely, the robot picks the simpler one: the one with fewer events that come from the past, then fewer events overall, then fewer matches.

### Step 9: Finding trends

A trend is a pattern from the past, such as "This team has had at least 4 shots on target in 8 of its last 10 games."

A pattern is only shown when it passes several checks:

- The team's own recent average is at or above the line.
- The opponent's average for what it allows is also at or above the line.
- The team and its opponent's matches actually cleared the line in most games.
- The line is not too easy. The robot works out what number would be realistic for this exact match, given who is playing. If a pattern is a line that a bookmaker would never offer because it is far too easy, the robot throws it away. For example, if a team usually has 17 shots, then "more than 11 shots" is too easy and is not shown.

Only the games played before the match date are used, so the robot cannot accidentally look into the future. If a piece of information is missing, it is skipped. It is never counted as zero, and it is never counted as a miss.

There is also a separate tool for looking at the trends of one chosen match. It can be started by hand from GitHub.

### Step 10: Building the web page

When everything is ready, the robot writes all of it into one web page, `docs/index.html`. It also saves the same information in a plain data file, `data/v2/latest.json`, which other programs can read.

---

## How Does the Robot Check Whether It Was Right?

A prediction program is only useful if it is honest about how well it does. OraclePitch has two ways of checking itself.

### The record book (the ledger)

Before every match, the robot writes down its guess in a file called `data/v2/ledger.csv`. It writes down the chances for the three results, the chance of more than 2.5 goals, the chance of both teams scoring, and the bundle with its events. Because the guess is saved before the match, nobody can quietly change it afterwards.

After the match is over and the result appears in the data, the robot grades its guess and updates a running record. Once it has graded some matches, the page header shows this record.

### Replaying old matches (the backtest)

The robot can also go back in time. It takes an old match, pretends that it only knows what was known the day before, makes a guess, and then compares the guess with what actually happened. It does this over and over, for 2,300 matches from the 2025-26 and 2026-27 seasons, always moving forward in time and never peeking at results.

The way to measure the guess is a score called log loss. A lower number is better. These are the results:

| What was compared | Score |
|---|---|
| OraclePitch, all leagues | 1.007 |
| A lazy guess that only uses how often each result usually happens in the league | 1.072 |
| The final bookmaker prices | 0.971 |

The honest meaning of this table: OraclePitch is clearly better than a lazy guess, but it is not yet as good as the bookmakers' final prices. The bookmakers are still ahead. This project does not claim to have found a secret way to beat them. It is an honest starting point that can be improved.

The same kind of check was done for the total goals and both-teams-to-score guesses, and the results are saved in `data/v2/backtest.json`.

---

## How Does It Run by Itself?

The project uses GitHub's built-in helpers, which are called workflows. A workflow is a list of jobs that GitHub runs on a timer, on a free computer in the cloud.

| Workflow | When it runs | What it does |
|---|---|---|
| Daily dashboard | Every day | Collects new results and odds, checks Premier League injuries, makes predictions for the next 3 days, builds the page, and saves everything back into the project. |
| Weekly ratings refresh | Every Monday | Downloads fresh ClubElo and expected goals lists. |
| Tests | Every day, and every time the code is changed | Runs all the small checks to make sure nothing is broken. |
| Update match data | Only when started by hand | Collects match data, and can reload every season from the start. |
| Trend preview | Only when started by hand | Shows the trends for one match that you choose. |
| Source check | Only when started by hand | Checks that the websites the project depends on are still working. |

Only one job is allowed to save changes to the project at a time, so two jobs can never overwrite each other's work.

---

## What Is Inside the Project?

### The folders

| Folder | What is in it |
|---|---|
| `engine/v2/` | The current brain of the project. It has the team strength scores, the goal guessing, the pretend matches, the combo builder, the trends, the record book, the backtest, and the page maker. |
| `engine/data/` | The collector. It goes to different websites and fetches results, odds, and match details, and stores them neatly. |
| `engine/trends/` | The pattern finder for a single match. It works out which trends are real and which ones are too easy. |
| `engine/model/` | An older version of the brain. It is kept for reference, and its tests are still run, but it no longer builds the page. |
| `engine/sources/` | Small helpers that know how to read data from specific websites. |
| `engine/output/` | Helpers for writing output pages. |
| `data/` | The notebook. It holds old match results, odds, strength lists, injuries, the record book, and the latest predictions. |
| `docs/` | The finished web page. |
| `tests/` | The checkers. These are small programs that test each part and make sure nothing is broken. |
| `scripts/` | Extra tools, such as the one that checks the data sources. |
| `.github/workflows/` | The timers that make everything run by itself. |

### The important files

| File | What it is |
|---|---|
| `docs/index.html` | The web page that people look at. |
| `data/v2/latest.json` | The same predictions, in a form that other programs can read. |
| `data/v2/ledger.csv` | The record book of every guess, saved before kickoff and graded afterwards. |
| `data/v2/backtest.json` | The results of replaying old matches. |
| `data/injuries.csv` | The list of injured players. |
| `data/power/clubelo.csv` and `data/power/xg.csv` | The two weekly strength lists. |
| `data/matches/` | Past results for each league. |
| `data/odds/` | Past bookmaker prices, kept only for comparison. They are not used by the robot to make its guesses. |
| `config.py` | Shared settings. |
| `requirements.txt` | The list of extra tools that the program needs to run. |

---

## How Do I Run It Myself?

You need Python installed on your computer. Open a terminal inside the project folder, and type these lines one at a time.

First, install the extra tools the project needs:

```bash
pip install -r requirements.txt
```

Next, collect fresh results and odds:

```bash
python -m engine.data.update
```

Next, check which Premier League players are injured:

```bash
python -m engine.v2.injuries_fpl
```

Next, make the predictions for the next 3 days and build the page:

```bash
python -m engine.v2.run --days 3
```

When it finishes, open `docs/index.html` in your web browser to see the result.

There are a few other useful commands:

```bash
python -m engine.v2.refresh
```
Downloads fresh ClubElo and expected goals lists right now, instead of waiting for Monday.

```bash
python -m engine.v2.backtest --from-season 2025
```
Replays old matches to test how good the robot is.

```bash
python tests/test_v2.py
```
Runs the checks for the current brain, to make sure nothing is broken.

---

## Where Does the Information Come From?

| Source | What it gives the project |
|---|---|
| football-data.co.uk | Past results, shots, shots on target, corners, cards, expected goals for some seasons, and bookmaker odds. |
| ClubElo | A public strength list of clubs. It shows the top 100 clubs, so clubs outside the top 100 use the robot's own list instead. |
| ESPN | Upcoming matches, results, and some match statistics. This is an unofficial source, so it can change without warning. |
| Fantasy Premier League | Free injury and availability information for the Premier League only. |
| FotMob | Some match information for the Saudi league. |

Please note: football-data.co.uk only allows its data to be used privately by individuals. It does not allow the data to be used in commercial products or to train AI systems. If you make this project public, think carefully about whether to share the raw data files, and read their terms first. One safe choice is to keep the repository private.

---

## What It Does Not Do

- It does not cover the Champions League.
- It does not predict tackles, throw-ins, or free kicks, because there is no free source of data for them.
- It does not try to guess which players will start a match.
- It only knows about injuries in the Premier League. For the other leagues, it assumes everyone is fit.
- It does not know the real bookmaker price of every part of a bundle, so it cannot tell you whether a bundle is good value.
- It does not promise that you will win anything. Football is hard to predict, even for the best programs, and the bookmakers are still more accurate than this project.

Please never risk money that you cannot afford to lose.

---

## Summary

OraclePitch reads thousands of old football matches, gives every team a fair strength score, and uses those scores to work out how many goals each team will probably score in an upcoming match. It then plays that match 12,000 times in its head to see how corners, shots, and cards behave, and builds bundles of events that are likely to happen together. It does all of this automatically every day, shows the results on a web page, writes down every guess before the match starts, and checks itself honestly afterwards.

---

## Changes in this version

- **Cards are gone.** Cards are too high-variance to price honestly (referee mood, how a match unfolds), so they no longer appear in trends, parlays, builders or the match page.
- **Trends are tighter.** A trend now needs the model's chance for that exact match to be between 55% and 78%, so near-certain "chalk" lines are dropped. "Team to score 1+" is still a trend (up to 92%), because the model is well calibrated there.
- **Parlays are less safe.** Every parlay must pay a fair price of at least 3.00 (it was 1.75), and no single leg may be above 80%. Within those rules it is still the most likely parlay.
- **Pick your bets.** Each match has a panel where you tick any markets. Goal markets are combined exactly from the score grid. Halves, corners and shots are multiplied as if independent, and the panel says so.
- **Half-time markets** (team to score in the 2nd half, 1st/2nd-half goals) use the league's second-half share of goals. A team-specific split was tested over the last season in five leagues and did slightly worse, so it is switched off.
- **Why lines.** Every row says why: expected goals and what happened in the last 5 games.
- **Model vs market.** If you add a free key from the-odds-api.com as a GitHub secret named `ODDS_API_KEY`, the page shows the bookmakers' consensus chance (margin removed) next to the model's, and lists where the model likes an outcome more than the market. Without a key this part is simply off. In testing the model is still behind the closing market, so a gap means "look closer", not "bet it".
- **Rest days** (league games only) are shown as context, not used by the model. Over 8,440 league matches, the home team with less rest actually did slightly better, because the busiest teams are often the strongest. Cup and European games are not in the data.
- **Fair price on trends.** Trend rows with a "today" chance show the fair price (1 divided by the chance).

### What is still missing

Referee and foul data, goal minutes (late goals), player-level props, lineups and news. These need data sources that are not in the project yet.

### Why your price and the bookmaker's price can be far apart

Measured on 2,360 past matches (`python -m engine.v2.calibrate`, shown on the page as "Can I trust a price gap?"):

- When the model rated an outcome 10+ points above the bookmakers' closing price, it said 49%, the market said 35%, and it **actually happened 35%**. The market was right. Large gaps are mostly model error, not value.
- The model's log loss was 0.992 against the market's 0.971, and mixing the model into the market made it worse at every weight.
- "Team to score 1+" chances are well calibrated (said 80%, got 80%), so those are fair to use.
- Bookmaker margin is about 5% on match result and over/under 2.5. A price a bit under fair is normal.
- Real gaps usually mean information the model lacks (lineups, injuries, rotation, news), or a market defined differently (extra time, lines, voids).

Absences are automatic. The Premier League uses the FPL feed (with player value). For La Liga, Bundesliga, Serie A, Ligue 1 and Saudi, `python -m engine.v2.absences` pulls injuries from API-Football every day. It needs one free key (api-football.com, 100 requests a day, about 15 used) saved as a GitHub secret named `API_FOOTBALL_KEY`. Without the key those leagues just stay neutral. Because the feed gives no player value, every absence counts a flat, deliberately small amount.

### Fixed in this version

- **Old injury snapshots were being added together.** `data/injuries.csv` keeps one snapshot per day, and the model summed all of them, so one absence could count many times and many Premier League teams were pushed to the 0.80 floor. Now only the newest fresh snapshot counts (older than 4 days is ignored). Premier League chances will shift because of this.

### New design

Midnight indigo with a violet and cyan accent (light mode is cool white). Home, draw and away have their own colours in a stacked bar, which is the standard way win probabilities are drawn on sports sites. Each match also has a scoreline heat map (home goals down, away goals across).
