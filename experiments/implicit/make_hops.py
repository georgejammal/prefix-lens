"""Generate city -> country -> property and city -> state -> capital questions.
GeoNames geographical identifiers are carried into each item for later checks.
"""

import json, random, re, unicodedata
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
src = HERE / "srcdata"


def save(name, data):
    (src / name).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def norm(x):
    return re.sub(
        r"[^a-z]",
        "",
        unicodedata.normalize("NFKD", x.lower()).encode("ascii", "ignore").decode(),
    )


# Keep countries with a well-defined majority language. Ambiguous city names
# are filtered manually. The prompt never contains the bridge or the answer.
places = """FR French Paris|Lyon|Marseille|Toulouse|Nantes|Bordeaux|Grenoble|Lille|Strasbourg|Montpellier|Cannes|Avignon
IT Italian Rome|Milan|Naples|Turin|Palermo|Genoa|Bologna|Venice|Florence|Verona|Pisa|Bari
DE German Berlin|Hamburg|Munich|Cologne|Stuttgart|Düsseldorf|Dresden|Leipzig|Dortmund|Bremen|Bonn|Heidelberg
ES Spanish Madrid|Barcelona|Valencia|Seville|Zaragoza|Bilbao|Málaga|Granada|Murcia|Alicante|Pamplona|Valladolid
PT Portuguese Lisbon|Porto|Braga|Coimbra|Faro|Évora
NL Dutch Amsterdam|Rotterdam|The Hague|Utrecht|Groningen|Eindhoven|Tilburg|Delft
SE Swedish Stockholm|Gothenburg|Malmö|Uppsala|Linköping|Örebro
DK Danish Copenhagen|Aarhus|Odense|Aalborg
NO Norwegian Oslo|Bergen|Trondheim|Stavanger
PL Polish Warsaw|Lodz|Krakow|Wroclaw|Poznan|Gdansk
GR Greek Athens|Thessaloniki|Patras|Piraeus
AT German Vienna|Graz|Linz|Salzburg|Innsbruck|Klagenfurt
TR Turkish Ankara|Istanbul|Bursa|Izmir|Antalya|Adana
JP Japanese Tokyo|Kyoto|Yokohama|Osaka|Nagoya|Sapporo|Fukuoka|Hiroshima|Kobe|Nagasaki|Sendai|Nara
TH Thai Bangkok|Phuket|Chiang Mai|Pattaya
VN Vietnamese Hanoi|Ho Chi Minh City|Haiphong|Da Nang
RU Russian Moscow|Saint Petersburg|Novosibirsk|Yekaterinburg|Kazan|Sochi
BR Portuguese São Paulo|Rio de Janeiro|Belo Horizonte|Fortaleza|Manaus|Brasília|Curitiba|Recife|Porto Alegre|Florianópolis
MX Spanish Tijuana|Puebla|Cancun|Monterrey|Oaxaca|Acapulco
AR Spanish Buenos Aires|Rosario|Mar del Plata|Salta
CO Spanish Bogota|Cali|Medellín|Barranquilla
PE Spanish Lima|Arequipa|Cusco|Chiclayo
CL Spanish Santiago|Antofagasta|Valparaíso|Viña del Mar
EG Arabic Cairo|Giza|Luxor|Aswan
IR Persian Tehran|Mashhad|Isfahan|Shiraz
AU English Canberra|Sydney|Melbourne|Brisbane|Perth|Adelaide
FI Finnish Helsinki|Espoo|Tampere|Turku
HU Hungarian Budapest|Debrecen|Szeged|Miskolc
RO Romanian Bucharest|Iași|Timișoara|Brașov
IE English Dublin|Cork|Limerick|Galway
UY Spanish Montevideo|Salto
VE Spanish Caracas|Maracaibo
SA Arabic Riyadh|Jeddah|Mecca|Dammam
CU Spanish Havana|Camagüey"""
states = """California|Sacramento|Los Angeles|San Diego|San Francisco|San Jose|Fresno|Oakland
Texas|Austin|Houston|Dallas|San Antonio|El Paso|Fort Worth|Amarillo
Florida|Tallahassee|Miami|Tampa|Orlando|Jacksonville|Fort Lauderdale|Daytona Beach
Illinois|Springfield|Chicago|Rockford|Naperville
New York|Albany|Buffalo|Rochester|Syracuse|Yonkers
Pennsylvania|Harrisburg|Philadelphia|Pittsburgh|Allentown
Ohio|Columbus|Cleveland|Cincinnati|Akron|Dayton
Washington|Olympia|Seattle|Spokane|Tacoma
Nevada|Carson City|Las Vegas|Reno
Arizona|Phoenix|Tucson|Scottsdale|Flagstaff
Oregon|Salem|Portland|Eugene
Wisconsin|Madison|Milwaukee|Green Bay|Kenosha
Michigan|Lansing|Detroit|Ann Arbor|Grand Rapids|Flint
Tennessee|Nashville|Memphis|Knoxville|Chattanooga
Colorado|Denver|Colorado Springs|Boulder|Fort Collins
North Carolina|Raleigh|Charlotte|Durham|Asheville
Georgia|Atlanta|Savannah|Macon
Louisiana|Baton Rouge|New Orleans|Lafayette
Alabama|Montgomery|Birmingham|Mobile|Tuscaloosa
Kentucky|Frankfort|Louisville|Lexington
Missouri|Jefferson City|St. Louis|Kansas City
Massachusetts|Boston|Worcester|Lowell
Minnesota|Saint Paul|Minneapolis|Duluth
Maryland|Annapolis|Baltimore
New Jersey|Trenton|Newark|Jersey City
Indiana|Indianapolis|Fort Wayne|South Bend
Virginia|Richmond|Virginia Beach|Norfolk|Roanoke
South Carolina|Columbia|Charleston|Greenville
Alaska|Juneau|Anchorage|Fairbanks
Iowa|Des Moines|Cedar Rapids|Davenport"""


def build():
    import geonamescache

    db = geonamescache.GeonamesCache()
    countries = db.get_countries()
    selected = defaultdict(set)
    lines = [line.split(" ", 2) for line in places.splitlines()]
    for code, _, cs in lines:
        selected[code].update(norm(c) for c in cs.split("|"))
    usa = [line.split("|") for line in states.splitlines()]
    abbreviations = {x["name"]: k for k, x in db.get_us_states().items()}
    selected["US"].update(norm(c) for s, k, *cs in usa for c in cs)
    index = defaultdict(list)
    for x in db.get_cities().values():
        code = x["countrycode"]
        if code not in selected:
            continue
        names = {norm(x["name"])} | {
            norm(a) for a in x["alternatenames"] if a.isascii()
        }
        for c in names & selected[code]:
            index[code, c].append(x)
    rows = []

    def push(c, code, bridge, relation, prompt, answer):
        cand = index[code, norm(c)]
        if code == "US":
            cand = [x for x in cand if x["admin1code"] == abbreviations[bridge]]
        if not cand:
            print("unverified", code, c)
            return
        x = max(cand, key=lambda r: r["population"])
        if norm(bridge) in norm(prompt) or norm(answer) in norm(prompt):
            return
        rows.append(
            dict(
                name=f"{relation}-{code}-{norm(c)}",
                prompt=prompt,
                category=relation,
                city=c,
                city_id=x["geonameid"],
                intermediate=bridge,
                answer=answer,
            )
        )

    for code, language, cs in lines:
        country = countries[code].copy()
        if code == "NL":
            country["name"] = "Netherlands"
        if code == "BR":
            country["capital"] = "Brasília"
        if code == "CO":
            country["capital"] = "Bogotá"
        for c in cs.split("|"):
            push(
                c,
                code,
                country["name"],
                "language",
                f"Fact: The most widely spoken language in the country where {c} is located is",
                language,
            )
            if norm(c) != norm(country["capital"]) and code != "MX":
                push(
                    c,
                    code,
                    country["name"],
                    "capital",
                    f"Fact: The capital of the country where {c} is located is",
                    country["capital"],
                )
    for state, cap, *cs in usa:
        for c in cs:
            push(
                c,
                "US",
                state,
                "state",
                f"Fact: The capital of the US state where {c} is located is",
                cap,
            )
    assert len({r["name"] for r in rows}) == len(rows)
    assert len({r["prompt"] for r in rows}) == len(rows)
    old = {
        x["prompt"].strip()
        for x in json.loads((src / "probe-swap.json").read_text())["items"]
    }
    old.update(
        x["prompt"].strip()
        for x in json.loads(
            (
                HERE.parent / "jpp_lens/data/jlens/evaluations/lens-eval-multihop.json"
            ).read_text()
        )["items"]
    )
    print("removed overlaps", [x["name"] for x in rows if x["prompt"].strip() in old])
    rows = [x for x in rows if x["prompt"].strip() not in old]
    rng = random.Random(1705)
    # Reciprocal targets, paired before any model answers or readouts are examined.
    for rel in ("language", "capital", "state"):
        xs = [x for x in rows if x["category"] == rel]
        print(rel, len(xs))
        rng.shuffle(xs)
        while len(xs) > 1:
            a = xs.pop()
            valid = [
                b
                for b in xs
                if b["answer"] != a["answer"]
                and b["intermediate"] != a["intermediate"]
                and all(
                    norm(y[k]) not in norm(x["prompt"])
                    for x, y in [(a, b), (b, a)]
                    for k in ["answer", "intermediate"]
                )
            ]
            if not valid:
                break
            b = valid[0]
            xs.remove(b)
            for t, u in ((a, b), (b, a)):
                t.update(
                    peer=u["name"], swap_to=u["intermediate"], swap_answer=u["answer"]
                )
    save("hops.json", rows)
    print("swap pool", sum("peer" in r for r in rows))


if __name__ == "__main__":
    build()
