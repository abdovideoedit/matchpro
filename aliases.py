"""Name mapping: openfootball / TheSportsDB team names -> football-data.co.uk names."""
from __future__ import annotations

import difflib
import re
import unicodedata

SUFFIXES = re.compile(
    r"\b(fc|cf|ca|sd|ud|rc|rcd|cd|sc|ac|as|ss|ssc|sv|vfb|vfl|tsg|bsc|cfc|afc|fk|club|"
    r"de|del|futbol|calcio|balompie|deportivo|real|racing|stade|olympique|sco|osc|us|ssd|1909|1901|1907|29|04|05|1899)\b"
)

ALIASES = {
    "E0": {
        "Brighton & Hove Albion FC": "Brighton", "Coventry City FC": "Coventry", "Hull City AFC": "Hull",
        "Ipswich Town FC": "Ipswich", "Leeds United FC": "Leeds", "Manchester City FC": "Man City",
        "Manchester United FC": "Man United", "Newcastle United FC": "Newcastle",
        "Tottenham Hotspur FC": "Tottenham", "Nott'm Forest": "Nott'm Forest", "Nottingham Forest FC": "Nott'm Forest",
        "Wolverhampton Wanderers FC": "Wolves", "West Ham United FC": "West Ham", "AFC Bournemouth": "Bournemouth",
        "Crystal Palace FC": "Crystal Palace", "Aston Villa FC": "Aston Villa", "Everton FC": "Everton",
        "Fulham FC": "Fulham", "Burnley FC": "Burnley", "Sunderland AFC": "Sunderland", "Arsenal FC": "Arsenal",
        "Brentford FC": "Brentford", "Chelsea FC": "Chelsea", "Liverpool FC": "Liverpool",
    },
    "SP1": {
        "Athletic Club": "Ath Bilbao", "Club Atlético de Madrid": "Ath Madrid", "Deportivo Alavés": "Alaves",
        "RC Celta de Vigo": "Celta", "RC Deportivo La Coruña": "La Coruna", "RCD Espanyol de Barcelona": "Espanol",
        "Rayo Vallecano de Madrid": "Vallecano", "Real Betis Balompié": "Betis",
        "Real Racing Club de Santander": "Santander", "Real Sociedad de Fútbol": "Sociedad",
        "FC Barcelona": "Barcelona", "Real Madrid CF": "Real Madrid", "Sevilla FC": "Sevilla",
        "Valencia CF": "Valencia", "Villarreal CF": "Villarreal", "Getafe CF": "Getafe", "CA Osasuna": "Osasuna",
        "RCD Mallorca": "Mallorca", "Girona FC": "Girona", "CD Leganés": "Leganes", "UD Las Palmas": "Las Palmas",
        "Deportivo Alavés ": "Alaves", "Elche CF": "Elche", "Levante UD": "Levante", "Real Oviedo": "Oviedo",
        "Málaga CF": "Malaga", "Cádiz CF": "Cadiz",
    },
    "I1": {
        "Bologna FC 1909": "Bologna", "Como 1907": "Como", "FC Internazionale Milano": "Inter",
        "Genoa CFC": "Genoa", "US Lecce": "Lecce", "AC Milan": "Milan", "AS Roma": "Roma",
        "SS Lazio": "Lazio", "SSC Napoli": "Napoli", "Juventus FC": "Juventus", "Atalanta BC": "Atalanta",
        "ACF Fiorentina": "Fiorentina", "Torino FC": "Torino", "Udinese Calcio": "Udinese",
        "Cagliari Calcio": "Cagliari", "US Sassuolo": "Sassuolo", "Hellas Verona FC": "Verona",
        "Parma Calcio 1913": "Parma", "Empoli FC": "Empoli", "Venezia FC": "Venezia", "AC Monza": "Monza",
        "US Cremonese": "Cremonese", "Pisa SC": "Pisa", "US Salernitana": "Salernitana",
    },
    "D1": {
        "1. FSV Mainz 05": "Mainz", "Bayer 04 Leverkusen": "Leverkusen", "Borussia Dortmund": "Dortmund",
        "Borussia Mönchengladbach": "M'gladbach", "FC Bayern München": "Bayern Munich",
        "Eintracht Frankfurt": "Ein Frankfurt", "1. FC Köln": "FC Koln", "VfB Stuttgart": "Stuttgart",
        "SC Freiburg": "Freiburg", "TSG Hoffenheim": "Hoffenheim", "VfL Wolfsburg": "Wolfsburg",
        "SV Werder Bremen": "Werder Bremen", "FC Augsburg": "Augsburg", "1. FC Union Berlin": "Union Berlin",
        "FC St. Pauli": "St Pauli", "1. FSV Mainz 05 ": "Mainz", "RB Leipzig": "RB Leipzig",
        "FC Schalke 04": "Schalke 04", "Hamburger SV": "Hamburg", "1. FC Heidenheim": "Heidenheim",
    },
    "F1": {
        "Angers SCO": "Angers", "Lille OSC": "Lille", "OGC Nice": "Nice", "Olympique Lyonnais": "Lyon",
        "Olympique de Marseille": "Marseille", "Paris Saint-Germain FC": "Paris SG",
        "RC Strasbourg Alsace": "Strasbourg", "Racing Club de Lens": "Lens", "Stade Brestois 29": "Brest",
        "Stade Rennais FC 1901": "Rennes", "AS Monaco FC": "Monaco", "FC Nantes": "Nantes",
        "Toulouse FC": "Toulouse", "Stade de Reims": "Reims", "AJ Auxerre": "Auxerre", "Le Havre AC": "Le Havre",
        "FC Lorient": "Lorient", "FC Metz": "Metz", "Paris FC": "Paris FC", "AS Saint-Étienne": "St Etienne",
    },
}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = s.lower().replace("-", " ").replace(".", " ").replace("'", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = SUFFIXES.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_resolver(div: str, known_teams):
    """Return a function mapping an external team name to the football-data name, or None."""
    aliases = ALIASES.get(div, {})
    by_norm = {norm(t): t for t in known_teams}
    cache: dict[str, str | None] = {}

    def resolve(name: str):
        if name in cache:
            return cache[name]
        out = None
        if name in aliases and aliases[name] in known_teams:
            out = aliases[name]
        elif name in known_teams:
            out = name
        else:
            n = norm(name)
            if n in by_norm:
                out = by_norm[n]
            else:
                cand = difflib.get_close_matches(n, list(by_norm), n=1, cutoff=0.88)
                if cand:
                    out = by_norm[cand[0]]
        cache[name] = out
        return out

    return resolve
