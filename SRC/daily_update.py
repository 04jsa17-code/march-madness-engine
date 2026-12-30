import os
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

SEASON = 2027
SEASON_START = "2026-10-25"
DAY_ZERO = pd.Timestamp("2026-11-02", tz="UTC")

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


if __name__ == "__main__":
    games = clean_games(pull_season())
    first = build_ratings_w(games)
    final = build_ratings_w(blowout_cap(games, first))
    final["Name"] = final["TeamID"].map(names)
    final = final.sort_values("AdjNet", ascending=False)
    final["Rank"] = range(1, len(final) + 1)
    final[["Rank", "Name", "TeamID", "AdjOff", "AdjDef", "AdjNet", "Poss"]].to_csv(
        OUT / "ratings.csv", index=False)
    print(f"{len(games)} team-games, {len(final)} teams")
    print(final[["Rank", "Name", "AdjNet"]].head(10).to_string(index=False))