import os
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "Reference"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

SEASON = 2027
SEASON_START = "2026-10-25"
DAY_ZERO = pd.Timestamp("2026-11-02", tz="UTC")

COEF = 0.1036
PREV_COEF = 0.0118
INTERCEPT = 0.0
N_SIMS = 1_000_000

api_key = os.environ.get("CBBD_KEY")
if not api_key:
    api_key = (Path.home() / "cbbd_key.txt").read_text().strip()

names = pd.read_csv(RAW / "MTeams.csv").set_index("TeamID")["TeamName"]
names[9001] = "West Florida"
spellings = pd.read_csv(RAW / "MTeamSpellings.csv", encoding="latin-1")
id_lookup = spellings.set_index("TeamNameSpelling")["TeamID"]
extra = {
    "ualbany": 1107, "app state": 1111, "ul monroe": 1419,
    "san josé state": 1363, "st. thomas-minnesota": 1472,
    "queens university": 1474, "miami": 1274,
    "ut rio grande valley": 1410, "west florida": 9001,
}
id_lookup = pd.concat([id_lookup, pd.Series(extra)])

keep = {
    "startDate": "Date",
    "teamStats.points.total": "PtsFor",
    "teamStats.fieldGoals.attempted": "FGA",
    "teamStats.rebounds.offensive": "OR",
    "teamStats.turnovers.total": "TO",
    "teamStats.freeThrows.attempted": "FTA",
    "opponentStats.points.total": "PtsAgainst",
    "opponentStats.fieldGoals.attempted": "OppFGA",
    "opponentStats.rebounds.offensive": "OppOR",
    "opponentStats.turnovers.total": "OppTO",
    "opponentStats.freeThrows.attempted": "OppFTA",
}


def pull_season():
    url = "https://api.collegebasketballdata.com/games/teams"
    headers = {"Authorization": f"Bearer {api_key}"}
    weeks = pd.date_range(SEASON_START, date.today(), freq="7D")
    pieces = []
    for start in weeks:
        end = start + pd.Timedelta(days=6)
        params = {"season": SEASON,
                  "startDateRange": start.strftime("%Y-%m-%d"),
                  "endDateRange": end.strftime("%Y-%m-%d")}
        resp = requests.get(url, headers=headers, params=params)
        resp.raise_for_status()
        pieces.append(pd.json_normalize(resp.json()))
    return pd.concat(pieces, ignore_index=True)


def clean_games(raw):
    df = raw[list(keep.keys())].rename(columns=keep)
    df["TeamID"] = raw["team"].str.lower().map(id_lookup)
    df["OppID"] = raw["opponent"].str.lower().map(id_lookup)
    df = df.dropna(subset=["TeamID", "OppID", "PtsFor", "PtsAgainst", "FGA", "OppFGA"])
    df["TeamID"] = df["TeamID"].astype(int)
    df["OppID"] = df["OppID"].astype(int)

    d1 = raw.loc[raw["conference"].notna(), "team"].str.lower().map(id_lookup)
    d1_ids = set(d1.dropna().astype(int))
    df = df[df["TeamID"].isin(d1_ids) & df["OppID"].isin(d1_ids)].copy()

    df["Poss"] = df["FGA"] - df["OR"] + df["TO"] + 0.475 * df["FTA"]
    df["OppPoss"] = df["OppFGA"] - df["OppOR"] + df["OppTO"] + 0.475 * df["OppFTA"]
    df["OffEff"] = df["PtsFor"] / df["Poss"] * 100
    df["DefEff"] = df["PtsAgainst"] / df["OppPoss"] * 100
    df["Season"] = SEASON
    df["DayNum"] = (pd.to_datetime(df["Date"]) - DAY_ZERO).dt.days.clip(lower=0)
    df["Weight"] = 1 + df["DayNum"] / 132
    return df


def build_ratings_w(tg):
    tg = tg.copy()
    avg = tg.groupby("Season")["OffEff"].mean().reset_index()
    avg = avg.rename(columns={"OffEff": "NCAAAvg"})
    tg["OffW"] = tg["OffEff"] * tg["Weight"]
    tg["DefW"] = tg["DefEff"] * tg["Weight"]
    tg["PossW"] = tg["Poss"] * tg["Weight"]
    ratings = tg.groupby(["Season", "TeamID"])[["OffW", "DefW", "PossW", "Weight"]].sum().reset_index()
    ratings["AdjOff"] = ratings["OffW"] / ratings["Weight"]
    ratings["AdjDef"] = ratings["DefW"] / ratings["Weight"]
    ratings["Poss"] = ratings["PossW"] / ratings["Weight"]
    for i in range(11):
        opp = ratings[["Season", "TeamID", "AdjOff", "AdjDef"]].rename(columns={
            "TeamID": "OppID", "AdjOff": "OppOffEff", "AdjDef": "OppDefEff"})
        t = tg.merge(opp, on=["Season", "OppID"]).merge(avg, on="Season")
        t["AdjOff"] = t["OffEff"] - (t["OppDefEff"] - t["NCAAAvg"])
        t["AdjDef"] = t["DefEff"] - (t["OppOffEff"] - t["NCAAAvg"])
        t["AdjOffW"] = t["AdjOff"] * t["Weight"]
        t["AdjDefW"] = t["AdjDef"] * t["Weight"]
        t["PossW"] = t["Poss"] * t["Weight"]
        ratings = t.groupby(["Season", "TeamID"])[["AdjOffW", "AdjDefW", "PossW", "Weight"]].sum().reset_index()
        ratings["AdjOff"] = ratings["AdjOffW"] / ratings["Weight"]
        ratings["AdjDef"] = ratings["AdjDefW"] / ratings["Weight"]
        ratings["Poss"] = ratings["PossW"] / ratings["Weight"]
    ratings["AdjNet"] = ratings["AdjOff"] - ratings["AdjDef"]
    return ratings


def blowout_cap(tg, first_pass):
    pct = first_pass.set_index("TeamID")["AdjNet"].rank(pct=True)
    tg = tg.copy()
    weak = (tg["OppID"].map(pct) <= 0.25) | (tg["TeamID"].map(pct) <= 0.25)
    margin = tg["OffEff"] - tg["DefEff"]
    cut = 0.5 * (margin.abs() - 36).clip(lower=0) * weak.astype(int)
    sign = np.sign(margin)
    tg["OffEff"] = tg["OffEff"] - sign * cut / 2
    tg["DefEff"] = tg["DefEff"] + sign * cut / 2
    return tg


def project_field(final, raw):
    confs = raw[["team", "conference"]].drop_duplicates().dropna()
    confs["TeamID"] = confs["team"].str.lower().map(id_lookup)
    confs = confs.dropna(subset=["TeamID"]).drop_duplicates("TeamID")
    confs["TeamID"] = confs["TeamID"].astype(int)

    pool = final.merge(confs[["TeamID", "conference"]], on="TeamID")
    pool = pool.sort_values("AdjNet", ascending=False)
    auto_bids = pool.drop_duplicates("conference").copy()
    n_at_large = 68 - len(auto_bids)
    at_large = pool[~pool["TeamID"].isin(auto_bids["TeamID"])].head(n_at_large).copy()
    return auto_bids, at_large


def seed_field(auto_bids, at_large):
    ff_eleven = at_large.tail(4)
    ff_sixteen = auto_bids.tail(4)
    field = pd.concat([auto_bids, at_large])
    main = field[(~field["TeamID"].isin(ff_eleven["TeamID"])) &
                 (~field["TeamID"].isin(ff_sixteen["TeamID"]))]
    main = main.sort_values("AdjNet", ascending=False).reset_index(drop=True).copy()

    regions = ["W", "X", "Y", "Z"]
    lines = []
    region_list = []
    for n in range(1, 17):
        if n == 11:
            lines += [n] * 2
            region_list += ["W", "Z"]
        elif n == 16:
            lines += [n] * 2
            region_list += ["X", "Z"]
        else:
            lines += [n] * 4
            region_list += regions if n % 2 == 1 else regions[::-1]
    main["Seed"] = [r + str(n).zfill(2) for r, n in zip(region_list, lines)]

    ff = pd.concat([
        ff_eleven.assign(Seed=["X11a", "X11b", "Y11a", "Y11b"]),
        ff_sixteen.assign(Seed=["W16a", "W16b", "Y16a", "Y16b"]),
    ])
    seeds = pd.concat([main[["Seed", "TeamID"]], ff[["Seed", "TeamID"]]])
    return dict(zip(seeds["Seed"], seeds["TeamID"]))


def simulate(team_seeds, final):
    r = final.set_index("TeamID")
    prev = pd.read_csv(RAW / "prev_ratings.csv").set_index("TeamID")["PrevNet"]
    r["PrevNet"] = prev.reindex(r.index).fillna(prev.quantile(0.25))

    slots = pd.read_csv(RAW / "MNCAATourneySlots.csv").query("Season == 2025")
    slot_map = slots.set_index("Slot")
    play_in = [s for s in slots["Slot"] if not s.startswith("R")]
    rounds = sorted([s for s in slots["Slot"] if s.startswith("R")])

    def win_prob(a, b):
        tempo = (r["Poss"].loc[a].to_numpy() + r["Poss"].loc[b].to_numpy()) / 2
        margin = (r["AdjNet"].loc[a].to_numpy() - r["AdjNet"].loc[b].to_numpy()) * tempo / 100
        prev_gap = r["PrevNet"].loc[a].to_numpy() - r["PrevNet"].loc[b].to_numpy()
        return 1 / (1 + np.exp(-(COEF * margin + PREV_COEF * prev_gap + INTERCEPT)))

    bracket = {seed: np.full(N_SIMS, tid, dtype=np.int32) for seed, tid in team_seeds.items()}
    for slot in play_in + rounds:
        a = bracket[slot_map.loc[slot, "StrongSeed"]]
        b = bracket[slot_map.loc[slot, "WeakSeed"]]
        bracket[slot] = np.where(np.random.rand(N_SIMS) < win_prob(a, b), a, b)

    labels = {1: "Round32", 2: "Sweet16", 3: "Elite8", 4: "Final4", 5: "TitleGame", 6: "Champion"}
    odds = pd.DataFrame({"TeamID": list(team_seeds.values())}).drop_duplicates()
    for rnd, label in labels.items():
        winners = np.concatenate([bracket[s] for s in rounds if s.startswith(f"R{rnd}")])
        counts = pd.Series(winners).value_counts() / N_SIMS
        odds[label] = odds["TeamID"].map(counts).fillna(0)
    odds["Name"] = odds["TeamID"].map(names)
    odds = odds.sort_values("Champion", ascending=False)

    picks = {}

    def lock(slot, tm):
        picks[slot] = tm
        for child in [slot_map.loc[slot, "StrongSeed"], slot_map.loc[slot, "WeakSeed"]]:
            if child in slot_map.index and (bracket[child] == tm).any():
                lock(child, tm)

    for slot in sorted(rounds, reverse=True) + play_in:
        if slot not in picks:
            lock(slot, pd.Series(bracket[slot]).value_counts().idxmax())

    pick_df = pd.DataFrame({"Slot": list(picks.keys()), "TeamID": list(picks.values())})
    pick_df["Round"] = [int(s[1]) if s.startswith("R") else 0 for s in pick_df["Slot"]]
    pick_df["Name"] = pick_df["TeamID"].map(names)
    pick_df = pick_df.sort_values(["Round", "Slot"])
    return odds, pick_df


if __name__ == "__main__":
    raw = pull_season()
    games = clean_games(raw)
    first = build_ratings_w(games)
    final = build_ratings_w(blowout_cap(games, first))
    final["Name"] = final["TeamID"].map(names)
    final = final.sort_values("AdjNet", ascending=False)
    final["Rank"] = range(1, len(final) + 1)
    final[["Rank", "Name", "TeamID", "AdjOff", "AdjDef", "AdjNet", "Poss"]].to_csv(
        OUT / "ratings.csv", index=False)
    print(f"{len(games)} team-games, {len(final)} teams")
    print(final[["Rank", "Name", "AdjNet"]].head(10).to_string(index=False))

    auto_bids, at_large = project_field(final, raw)
    team_seeds = seed_field(auto_bids, at_large)
    odds, picks = simulate(team_seeds, final)
    cols = ["Name", "TeamID", "Round32", "Sweet16", "Elite8", "Final4", "TitleGame", "Champion"]
    odds[cols].to_csv(OUT / "title_odds.csv", index=False)
    picks[["Round", "Slot", "Name", "TeamID"]].to_csv(OUT / "bracket.csv", index=False)
    print(odds[["Name", "Champion"]].head(10).to_string(index=False))
    print(len(picks), "bracket picks; champion:", picks.loc[picks["Slot"] == "R6CH", "Name"].iloc[0])