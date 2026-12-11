import ast
import operator as op
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
from langchain_core.tools import tool

http = httpx.Client(timeout=15, follow_redirects=True, headers={"User-Agent": "lyzr-router"})


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Returns titles, URLs and snippets."""
    from ddgs import DDGS
    hits = DDGS().text(query, max_results=5)
    return "\n\n".join(f"{h['title']}\n{h['href']}\n{h['body']}" for h in hits) or "No results."


@tool
def wikipedia(topic: str) -> str:
    """Get the Wikipedia summary of a topic, person, place or concept."""
    titles = http.get("https://en.wikipedia.org/w/api.php",
                      params={"action": "opensearch", "search": topic, "limit": 1}).json()[1]
    if not titles:
        return f"No article for '{topic}'."
    d = http.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{titles[0]}").json()
    return f"{d['title']}: {d['extract']}\n{d['content_urls']['desktop']['page']}"


@tool
def fetch_url(url: str) -> str:
    """Read a web page as plain text (first 4000 chars)."""
    html = re.sub(r"(?is)<(script|style|head).*?</\1>", " ", http.get(url).text)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()[:4000]


@tool
def weather(city: str, days: int = 3) -> str:
    """Current weather and daily forecast (1-7 days) for a city, in °C."""
    geo = http.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1}).json()
    if not geo.get("results"):
        return f"Unknown place '{city}'."
    p = geo["results"][0]
    f = http.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": p["latitude"], "longitude": p["longitude"], "timezone": "auto",
        "forecast_days": min(max(days, 1), 7),
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "daily": "temperature_2m_min,temperature_2m_max,precipitation_probability_max",
    }).json()
    c, d = f["current"], f["daily"]
    out = [f"{p['name']}, {p.get('country', '')} now: {c['temperature_2m']}°C, "
           f"humidity {c['relative_humidity_2m']}%, wind {c['wind_speed_10m']} km/h"]
    out += [f"{t}: {lo}-{hi}°C, rain {pr}%" for t, lo, hi, pr in zip(
        d["time"], d["temperature_2m_min"], d["temperature_2m_max"], d["precipitation_probability_max"])]
    return "\n".join(out)


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert money using live ECB exchange rates, e.g. (100, 'USD', 'INR')."""
    f, t = from_currency.upper(), to_currency.upper()
    d = http.get("https://api.frankfurter.app/latest", params={"amount": amount, "from": f, "to": t}).json()
    return f"{amount} {f} = {d['rates'][t]} {t} (rate date {d['date']})"


_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.USub: op.neg}


def _eval(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_eval(n.left), _eval(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_eval(n.operand))
    raise ValueError("only numbers and + - * / % ** allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate arithmetic like '1500*1.18' or '(250000*0.07)/12'."""
    return str(_eval(ast.parse(expression.replace("^", "**"), mode="eval").body))


@tool
def current_time(timezone: str = "Asia/Kolkata") -> str:
    """Current date and time in an IANA timezone, e.g. 'America/New_York'."""
    return datetime.now(ZoneInfo(timezone)).strftime("%A %d %b %Y, %I:%M %p %Z")


RESEARCH_TOOLS = [web_search, wikipedia, fetch_url]
UTILITY_TOOLS = [weather, convert_currency, calculator, current_time]