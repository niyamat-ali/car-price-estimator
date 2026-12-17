import base64
import json
import os
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AutoWorth | Used Car Price Estimator", page_icon="🚗", layout="wide")

AMBER, CYAN, VIOLET, INK, MUTED = "#F59E0B", "#38BDF8", "#A78BFA", "#E6EDF7", "#93A4BF"
PAGES = ["🏁 Home", "💰 Price Estimator", "📊 Market Explorer", "🧪 Model Performance", "ℹ️ About"]
STATES = {"al": "Alabama", "ak": "Alaska", "az": "Arizona", "ar": "Arkansas", "ca": "California", "co": "Colorado",
          "ct": "Connecticut", "de": "Delaware", "dc": "District of Columbia", "fl": "Florida", "ga": "Georgia",
          "hi": "Hawaii", "id": "Idaho", "il": "Illinois", "in": "Indiana", "ia": "Iowa", "ks": "Kansas",
          "ky": "Kentucky", "la": "Louisiana", "me": "Maine", "md": "Maryland", "ma": "Massachusetts",
          "mi": "Michigan", "mn": "Minnesota", "ms": "Mississippi", "mo": "Missouri", "mt": "Montana",
          "ne": "Nebraska", "nv": "Nevada", "nh": "New Hampshire", "nj": "New Jersey", "nm": "New Mexico",
          "ny": "New York", "nc": "North Carolina", "nd": "North Dakota", "oh": "Ohio", "ok": "Oklahoma",
          "or": "Oregon", "pa": "Pennsylvania", "ri": "Rhode Island", "sc": "South Carolina", "sd": "South Dakota",
          "tn": "Tennessee", "tx": "Texas", "ut": "Utah", "vt": "Vermont", "va": "Virginia", "wa": "Washington",
          "wv": "West Virginia", "wi": "Wisconsin", "wy": "Wyoming"}


# ------------------------------------------------------------------ artwork (inline SVG, no external images)
BODIES = {
    "sedan": ("M20 104 Q20 86 46 82 L102 74 Q126 44 168 40 L256 40 Q292 44 314 72 L362 80 Q386 84 386 104 L386 110 L20 110 Z",
              "M122 72 Q138 52 170 48 L206 48 L206 72 Z", "M214 48 L254 48 Q278 52 294 72 L214 72 Z", (96, 316)),
    "suv": ("M18 106 Q18 86 42 82 L92 76 L118 42 L290 42 Q316 46 330 76 L368 82 Q388 86 388 106 L388 112 L18 112 Z",
            "M128 50 L198 50 L198 76 L110 76 Z", "M206 50 L288 50 Q304 54 316 76 L206 76 Z", (96, 322)),
    "truck": ("M14 108 L14 90 Q14 82 30 80 L62 78 L90 46 L176 46 L198 78 L218 80 L218 64 L390 64 L390 108 Z",
              "M100 54 L170 54 L186 78 L84 78 Z", "M190 54 L214 54 L214 78 L196 78 Z", (92, 332)),
}


def car_svg(uid, kind="sedan", body=AMBER, body2="#B45309", glass="#0B1220", tire="#0A0F1C",
            rim="#9CA3AF", lights=True, shadow=True):
    d, w1, w2, wheels = BODIES[kind]
    parts = [f'<svg viewBox="0 0 400 150" xmlns="http://www.w3.org/2000/svg">',
             f'<defs><linearGradient id="g{uid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{body}"/>'
             f'<stop offset="1" stop-color="{body2}"/></linearGradient></defs>']
    if shadow:
        parts.append('<ellipse cx="200" cy="140" rx="175" ry="6" fill="rgba(0,0,0,.4)"/>')
    parts.append(f'<path d="{d}" fill="url(#g{uid})"/>')
    parts.append(f'<path d="{w1}" fill="{glass}" opacity=".88"/><path d="{w2}" fill="{glass}" opacity=".88"/>')
    if lights:
        parts.append('<rect x="374" y="90" width="12" height="8" rx="3" fill="#FDE68A"/>'
                     '<rect x="14" y="92" width="8" height="8" rx="2" fill="#EF4444"/>')
    for cx in wheels:
        parts.append(f'<circle cx="{cx}" cy="112" r="31" fill="{glass}"/><g class="wheel">'
                     f'<circle cx="{cx}" cy="112" r="26" fill="{tire}"/><circle cx="{cx}" cy="112" r="15" fill="{rim}"/>'
                     f'<path d="M{cx} 98V126M{cx - 14} 112H{cx + 14}M{cx - 10} 102L{cx + 10} 122M{cx + 10} 102L{cx - 10} 122" '
                     f'stroke="{tire}" stroke-width="3"/><circle cx="{cx}" cy="112" r="4" fill="{tire}"/></g>')
    parts.append("</svg>")
    return "".join(parts)


def ui(s):
    """Render HTML. Joined to one line so Markdown does not break the block."""
    st.markdown(" ".join(l.strip() for l in s.strip().splitlines() if l.strip()), unsafe_allow_html=True)


def asset_b64(name):
    p = os.path.join("assets", name)
    return base64.b64encode(open(p, "rb").read()).decode() if os.path.exists(p) else None


def usd(x):          # for HTML (the $ sign is written as an entity so Markdown never reads it as maths)
    return f"&#36;{x:,.0f}"


def nice(v):
    return "Not specified" if v == "unknown" else str(v).title()


def style(fig, h=380):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color=INK, height=h,
                      margin=dict(l=0, r=0, t=40, b=0), colorway=[AMBER, CYAN, VIOLET, "#34D399", "#F87171"])
    fig.update_xaxes(gridcolor="rgba(255,255,255,.07)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)")
    return fig


# ------------------------------------------------------------------ global look
bg_car = quote(car_svg("bg", "sedan", "rgba(255,255,255,0.045)", "rgba(255,255,255,0.045)", "rgba(11,18,32,0.0)",
                       "rgba(255,255,255,0.06)", "rgba(255,255,255,0.05)", lights=False, shadow=False))
page_photo = asset_b64("background.jpg")
photo_layer = (f'linear-gradient(rgba(11,18,32,.88),rgba(11,18,32,.92)),url("data:image/jpeg;base64,{page_photo}") '
               f'center/cover fixed,') if page_photo else ""
st.markdown(f"""<style>
.stApp,[data-testid="stAppViewContainer"]{{background:url("data:image/svg+xml;utf8,{bg_car}") no-repeat right 30px bottom 30px/640px auto fixed,
{photo_layer}radial-gradient(1100px 520px at 88% -8%,rgba(245,158,11,.15),transparent 60%),
radial-gradient(900px 520px at -8% 108%,rgba(56,189,248,.12),transparent 60%),#0B1220;}}
[data-testid="stMain"],header[data-testid="stHeader"]{{background:transparent}}
</style>""", unsafe_allow_html=True)

ui("""<style>
.block-container{padding-top:1.3rem;max-width:1250px}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#09111F,#0E1830);border-right:1px solid rgba(255,255,255,.07)}
div[role="radiogroup"]>label{padding:.55rem .8rem;border-radius:10px;margin-bottom:.25rem;border:1px solid transparent;transition:all .2s}
div[role="radiogroup"]>label:hover{background:rgba(245,158,11,.12)}
div[role="radiogroup"]>label:has(input:checked){background:rgba(245,158,11,.18);border-color:rgba(245,158,11,.55)}
div[data-testid="stMetric"]{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.1);border-radius:14px;padding:.9rem 1.1rem;animation:up .7s ease both;backdrop-filter:blur(6px)}
div[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(255,255,255,.03);border-radius:16px}
.wheel{animation:spin 1s linear infinite;transform-box:fill-box;transform-origin:center}
.title{font-size:2rem;font-weight:800;letter-spacing:-.5px;margin:0}
.sub{color:#93A4BF;margin:.1rem 0 1rem}
.brand{display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .8rem}
.brand svg{width:64px}.brand b{font-size:1.25rem}.brand small{display:block;color:#93A4BF;font-size:.72rem}
.hero{position:relative;height:370px;border-radius:22px;overflow:hidden;border:1px solid rgba(255,255,255,.1);margin-bottom:1.2rem;
 background:linear-gradient(180deg,#040814 0%,#0D1A35 58%,#1B2B4D 100%);box-shadow:0 20px 60px rgba(0,0,0,.45)}
.hero .stars{position:absolute;inset:0;animation:twinkle 3s ease-in-out infinite alternate;
 background-image:radial-gradient(1.6px 1.6px at 8% 18%,#fff,transparent),radial-gradient(1.2px 1.2px at 22% 42%,#fff,transparent),
 radial-gradient(1.6px 1.6px at 37% 12%,#fff,transparent),radial-gradient(1.2px 1.2px at 55% 30%,#fff,transparent),
 radial-gradient(1.6px 1.6px at 71% 14%,#fff,transparent),radial-gradient(1.2px 1.2px at 88% 36%,#fff,transparent),
 radial-gradient(1.4px 1.4px at 46% 52%,#fff,transparent),radial-gradient(1.4px 1.4px at 94% 10%,#fff,transparent)}
.hero .moon{position:absolute;top:34px;right:12%;width:54px;height:54px;border-radius:50%;background:#FDE68A;box-shadow:0 0 50px 12px rgba(253,230,138,.35);animation:glow 4s ease-in-out infinite alternate}
.hero .skyline{position:absolute;left:0;right:0;bottom:70px;height:130px;background-repeat:repeat-x;background-size:640px 130px;animation:pan 46s linear infinite}
.hero .road{position:absolute;left:0;right:0;bottom:0;height:70px;background:#070C18;border-top:3px solid #22304F}
.hero .lane{position:absolute;top:32px;left:0;right:0;height:4px;background:repeating-linear-gradient(90deg,#F59E0B 0 46px,transparent 46px 92px);animation:lane .55s linear infinite}
.hero .car{position:absolute;right:7%;bottom:18px;width:340px;animation:bob 1.1s ease-in-out infinite}
.hero .beam{position:absolute;left:100%;bottom:42px;width:260px;height:70px;clip-path:polygon(0 42%,100% 0,100% 100%,0 58%);
 background:linear-gradient(90deg,rgba(253,230,138,.5),transparent);animation:flick 2.4s ease-in-out infinite}
.hero .txt{position:absolute;left:5%;top:15%;max-width:52%;z-index:2;animation:up .9s ease both}
.hero h1{font-size:3rem;font-weight:800;margin:0;line-height:1.05;letter-spacing:-1px}
.hero h1 span{color:#F59E0B}
.hero p{color:#B8C6DD;font-size:1.05rem;margin:.7rem 0 1rem}
.chip{display:inline-block;padding:.28rem .7rem;border-radius:99px;font-size:.78rem;margin:0 .35rem .35rem 0;background:rgba(245,158,11,.14);border:1px solid rgba(245,158,11,.4);color:#FCD34D}
.chip.c{background:rgba(56,189,248,.12);border-color:rgba(56,189,248,.4);color:#7DD3FC}
.strip{position:relative;height:84px;overflow:hidden;border-radius:14px;margin:.4rem 0 1.2rem;background:#070C18;border:1px solid rgba(255,255,255,.08)}
.strip:after{content:"";position:absolute;left:0;right:0;bottom:12px;height:3px;background:repeating-linear-gradient(90deg,rgba(245,158,11,.7) 0 30px,transparent 30px 60px);animation:lane .8s linear infinite}
.strip div{position:absolute;bottom:18px;width:130px;animation:pass 16s linear infinite}
.card{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.1);border-radius:16px;padding:1rem 1.1rem;height:100%;animation:up .8s ease both;transition:transform .25s,border-color .25s}
.card:hover{transform:translateY(-5px);border-color:rgba(245,158,11,.6)}
.card svg{width:120px;display:block;margin-bottom:.3rem}.card b{font-size:1.02rem}.card p{color:#93A4BF;margin:.3rem 0 0;font-size:.92rem}
.est{border-radius:20px;padding:1.4rem 1.6rem;margin-bottom:.9rem;background:linear-gradient(135deg,rgba(245,158,11,.22),rgba(56,189,248,.12));
 border:1px solid rgba(245,158,11,.55);animation:up .6s ease both,pulse 3s ease-in-out infinite}
.est .l{color:#FCD34D;font-size:.9rem;text-transform:uppercase;letter-spacing:.12em}
.est .v{font-size:3.1rem;font-weight:800;line-height:1.15}
.est .r{color:#CBD5E1;margin:.1rem 0 .6rem}
@keyframes up{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-3px)}}
@keyframes lane{to{background-position:-92px 0}}
@keyframes pan{to{background-position:-640px 0}}
@keyframes twinkle{from{opacity:.45}to{opacity:1}}
@keyframes glow{from{box-shadow:0 0 40px 8px rgba(253,230,138,.25)}to{box-shadow:0 0 60px 16px rgba(253,230,138,.45)}}
@keyframes flick{0%,100%{opacity:.85}50%{opacity:.55}}
@keyframes pass{from{left:-160px}to{left:105%}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 rgba(245,158,11,0)}50%{box-shadow:0 0 34px rgba(245,158,11,.28)}}
@media(max-width:900px){.hero .car{width:210px;opacity:.9}.hero h1{font-size:2.1rem}.hero .txt{max-width:80%}}
</style>""")

sky = quote('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 130"><g fill="#101C38">'
            '<rect x="0" y="60" width="40" height="70"/><rect x="48" y="30" width="34" height="100"/><rect x="90" y="70" width="50" height="60"/>'
            '<rect x="150" y="20" width="30" height="110"/><rect x="190" y="52" width="46" height="78"/><rect x="246" y="78" width="40" height="52"/>'
            '<rect x="296" y="36" width="36" height="94"/><rect x="342" y="62" width="52" height="68"/><rect x="404" y="14" width="30" height="116"/>'
            '<rect x="444" y="56" width="44" height="74"/><rect x="498" y="82" width="34" height="48"/><rect x="540" y="40" width="40" height="90"/>'
            '<rect x="590" y="66" width="50" height="64"/></g><g fill="#F59E0B" opacity=".55"><rect x="56" y="44" width="4" height="5"/>'
            '<rect x="64" y="60" width="4" height="5"/><rect x="156" y="36" width="4" height="5"/><rect x="304" y="52" width="4" height="5"/>'
            '<rect x="412" y="30" width="4" height="5"/><rect x="418" y="50" width="4" height="5"/><rect x="548" y="56" width="4" height="5"/></g></svg>')
hero_photo = asset_b64("hero.jpg")
hero_bg = (f'style="background:linear-gradient(rgba(4,8,20,.45),rgba(4,8,20,.8)),url(data:image/jpeg;base64,{hero_photo}) center/cover"'
           if hero_photo else "")


# ------------------------------------------------------------------ data
@st.cache_resource
def load_model():
    with open("car_options.json") as f:
        opts = json.load(f)
    return joblib.load("car_model.joblib"), opts


@st.cache_data
def load_sample():
    return pd.read_csv("cars_sample.csv")


try:
    MODEL, OPTS = load_model()
    SAMPLE = load_sample()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Upload all files from the Colab export to the same GitHub folder as app.py.")
    st.stop()
META = OPTS["meta"]
FINAL = META["final"]
DATA_YEAR = META.get("data_year", 2021)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    ui(f'<div class="brand">{car_svg("side", "sedan", lights=False, shadow=False)}<div><b>AutoWorth</b><small>USED CAR PRICE ESTIMATOR</small></div></div>')
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption(f"Trained on {META['n_listings']:,} real US listings from April to May {DATA_YEAR}. "
               "Estimates are a guide, not a valuation.")


# ------------------------------------------------------------------ pages
def home():
    ui(f"""<div class="hero" {hero_bg}><div class="stars"></div><div class="moon"></div>
    <div class="skyline" style='background-image:url("data:image/svg+xml;utf8,{sky}")'></div>
    <div class="txt"><h1>What is your car <span>really</span> worth?</h1>
    <p>Machine learning trained on {META['n_listings']:,} real used car listings. Pick a car, get a price and a likely range in seconds.</p>
    <span class="chip">XGBoost model</span><span class="chip c">Strict leakage-checked test</span><span class="chip">Live market charts</span></div>
    <div class="road"><div class="lane"></div></div>
    <div class="car">{car_svg("hero", "sedan")}<div class="beam"></div></div></div>""")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings analysed", f"{META['n_listings']:,}")
    c2.metric("Brands", META["n_brands"])
    c3.metric("Models recognised", f"{META['n_models']:,}")
    c4.metric("Typical error", f"{FINAL['Median % error']}%")

    strip = "".join(f'<div style="animation-delay:{-i * 4.2}s">{car_svg(f"s{i}", k, b, b2, lights=False, shadow=False)}</div>'
                    for i, (k, b, b2) in enumerate([("sedan", AMBER, "#B45309"), ("suv", CYAN, "#0369A1"),
                                                    ("truck", VIOLET, "#6D28D9"), ("sedan", "#34D399", "#047857")]))
    ui(f'<div class="strip">{strip}</div>')

    a, b, c = st.columns(3)
    for col, (kind, c1_, c2_, t, d, i) in zip((a, b, c), [
            ("sedan", AMBER, "#B45309", "1. Describe the car", "Brand, model, year, mileage, condition and where it is listed.", 1),
            ("suv", CYAN, "#0369A1", "2. Get an estimate", "The model predicts the price and a likely range based on similar cars.", 2),
            ("truck", VIOLET, "#6D28D9", "3. Explore the market", "See depreciation, brand prices and how mileage changes value.", 3)]):
        with col:
            ui(f'<div class="card" style="animation-delay:{i * .12}s">{car_svg(f"h{i}", kind, c1_, c2_, lights=False, shadow=False)}<b>{t}</b><p>{d}</p></div>')

    st.subheader("Average asking price by car age")
    g = SAMPLE[SAMPLE["car_age"] <= 25].groupby("car_age")["price"].median().reset_index()
    fig = px.area(g, x="car_age", y="price", labels={"car_age": "Car age (years)", "price": "Median price (USD)"})
    fig.update_traces(line_color=AMBER, fillcolor="rgba(245,158,11,.18)")
    st.plotly_chart(style(fig, 330))


def estimator():
    ui('<div class="title">Price Estimator</div><div class="sub">Describe the car and see its estimated market price instantly.</div>')
    left, right = st.columns([1, 1.35], gap="large")
    mods = OPTS["models_by_manufacturer"]
    makers = sorted(mods)

    def pick(label, options, default, fmt=nice):
        return st.selectbox(label, options, index=options.index(default) if default in options else 0, format_func=fmt)

    with left:
        with st.container(border=True):
            st.markdown("**The car**")
            maker = pick("Brand", makers, "toyota", lambda v: v.title())
            mlist = mods[maker] + ["other"]
            model_name = st.selectbox("Model", mlist, format_func=lambda v: "Other / not listed" if v == "other" else v.title())
            c1, c2 = st.columns(2)
            year = c1.selectbox("Year", list(range(2022, 1989, -1)), index=8)
            odo = c2.number_input("Mileage (miles)", 0, 400_000, 60_000, 1_000)
            c3, c4 = st.columns(2)
            cond = c3.selectbox("Condition", OPTS["condition"], index=OPTS["condition"].index("good") if "good" in OPTS["condition"] else 0, format_func=nice)
            fuel = c4.selectbox("Fuel", OPTS["fuel"], index=OPTS["fuel"].index("gas") if "gas" in OPTS["fuel"] else 0, format_func=nice)
            states = sorted(OPTS["state_coords"], key=lambda s: STATES.get(s, s))
            state = st.selectbox("State", states, index=states.index("ca") if "ca" in states else 0,
                                 format_func=lambda s: STATES.get(s, s.upper()))
            with st.expander("More details (optional)"):
                trans = pick("Transmission", OPTS["transmission"], "automatic")
                drive = pick("Drive", OPTS["drive"], "unknown")
                btype = pick("Body type", OPTS["type"], "unknown")
                cyl = pick("Cylinders", OPTS["cylinders"], "unknown")
                color = pick("Colour", OPTS["paint_color"], "unknown")
                title = pick("Title status", OPTS["title_status"], "clean")

    age = max(0, DATA_YEAR - year)
    lat, lon = OPTS["state_coords"][state]
    base = dict(manufacturer=maker, model=model_name, condition=cond, cylinders=cyl, fuel=fuel, odometer=float(odo),
                title_status=title, transmission=trans, drive=drive, type=btype, paint_color=color,
                state=state, lat=lat, long=lon, car_age=float(age))
    log_pred = float(MODEL.predict(pd.DataFrame([base]))[0])
    price = float(np.expm1(log_pred))
    low, high = float(np.expm1(log_pred + META["q10"])), float(np.expm1(log_pred + META["q90"]))

    with right:
        ui(f"""<div class="est"><div class="l">Estimated market price</div><div class="v">{usd(price)}</div>
        <div class="r">Likely range: {usd(low)} to {usd(high)}</div>
        <span class="chip">{year} {maker.title()} {'' if model_name == 'other' else model_name.title()}</span>
        <span class="chip c">{odo:,} miles</span><span class="chip">{age} yrs old</span><span class="chip c">{STATES.get(state, state)}</span></div>""")
        t1, t2, t3 = st.tabs(["Mileage effect", "Age effect", "Similar cars"])
        with t1:
            odos = np.linspace(0, 250_000, 26)
            ps = np.expm1(MODEL.predict(pd.DataFrame([{**base, "odometer": o} for o in odos])))
            fig = go.Figure(go.Scatter(x=odos, y=ps, mode="lines", line=dict(color=AMBER, width=3), name="Predicted"))
            fig.add_trace(go.Scatter(x=[odo], y=[price], mode="markers", marker=dict(size=13, color=CYAN), name="Your car"))
            st.plotly_chart(style(fig.update_layout(xaxis_title="Mileage", yaxis_title="Predicted price (USD)", title="Same car, different mileage")))
        with t2:
            ages = np.arange(0, 21)
            ps = np.expm1(MODEL.predict(pd.DataFrame([{**base, "car_age": float(a), "odometer": float(a * 12_000)} for a in ages])))
            fig = go.Figure(go.Scatter(x=ages, y=ps, mode="lines+markers", line=dict(color=CYAN, width=3), name="Predicted"))
            st.plotly_chart(style(fig.update_layout(xaxis_title="Age (years)", yaxis_title="Predicted price (USD)", title="Same car at different ages (about 12,000 miles per year)")))
        with t3:
            peers = SAMPLE[(SAMPLE["manufacturer"] == maker) & ((SAMPLE["car_age"] - age).abs() <= 2)]
            scope = f"{maker.title()} cars aged {max(age - 2, 0)} to {age + 2} years"
            if len(peers) < 30:
                peers, scope = SAMPLE[SAMPLE["manufacturer"] == maker], f"all {maker.title()} listings"
            fig = px.histogram(peers, x="price", nbins=30, color_discrete_sequence=[AMBER], labels={"price": "Listed price (USD)"})
            fig.add_vline(x=price, line_dash="dash", line_color=CYAN, annotation_text="Your estimate")
            st.plotly_chart(style(fig.update_layout(title=f"Where it sits among {len(peers):,} {scope}")))
        st.caption(f"The range covers the middle 80% of errors on cars the model had never seen (typical error about {FINAL['Median % error']}%). "
                   f"Prices are {DATA_YEAR} US asking prices.")


def explorer():
    ui('<div class="title">Market Explorer</div><div class="sub">See how prices move with age, brand, body type and location.</div>')
    top = SAMPLE["manufacturer"].value_counts().head(25).index.tolist()
    top = [m for m in top if m != "unknown"]
    t1, t2, t3, t4, t5 = st.tabs(["Depreciation", "Brands", "Body and fuel", "Mileage", "States"])
    with t1:
        pre = [m for m in ["toyota", "ford", "bmw", "honda", "chevrolet"] if m in top]
        sel = st.multiselect("Compare brands", top, default=pre, format_func=str.title)
        d = SAMPLE[SAMPLE["manufacturer"].isin(sel) & (SAMPLE["car_age"] <= 20)]
        g = d.groupby(["manufacturer", "car_age"])["price"].agg(["count", "median"]).reset_index()
        g = g[g["count"] >= 5]
        if g.empty:
            st.info("Pick at least one brand.")
        else:
            st.plotly_chart(style(px.line(g, x="car_age", y="median", color="manufacturer", markers=True,
                                         labels={"car_age": "Car age (years)", "median": "Median price (USD)", "manufacturer": "Brand"},
                                         title="How fast each brand loses value")))
    with t2:
        g = SAMPLE[SAMPLE["manufacturer"] != "unknown"].groupby("manufacturer")["price"].agg(["count", "median"]).reset_index()
        g = g[g["count"] >= 100].nlargest(20, "median").sort_values("median")
        g["manufacturer"] = g["manufacturer"].str.title()
        st.plotly_chart(style(px.bar(g, x="median", y="manufacturer", orientation="h", color="median",
                                    color_continuous_scale="YlOrRd", labels={"median": "Median price (USD)", "manufacturer": ""},
                                    title="Most expensive brands (median asking price)"), 520))
    with t3:
        c1, c2 = st.columns(2)
        d = SAMPLE[SAMPLE["type"] != "unknown"]
        c1.plotly_chart(style(px.box(d, x="type", y="price", log_y=True, color="type", labels={"type": "Body type", "price": "Price (USD)"},
                                     title="Price spread by body type (log scale)").update_layout(showlegend=False)))
        f = SAMPLE[SAMPLE["fuel"] != "unknown"].groupby("fuel")["price"].median().reset_index()
        c2.plotly_chart(style(px.bar(f, x="fuel", y="price", labels={"fuel": "Fuel", "price": "Median price (USD)"},
                                    title="Median price by fuel type").update_traces(marker_color=CYAN)))
    with t4:
        d = SAMPLE[SAMPLE["odometer"] <= 300_000]
        st.plotly_chart(style(px.density_heatmap(d, x="odometer", y="price", nbinsx=45, nbinsy=40, color_continuous_scale="YlOrRd",
                                                labels={"odometer": "Mileage", "price": "Price (USD)"},
                                                title="Where most listings sit: mileage vs price"), 460))
    with t5:
        g = SAMPLE.groupby("state")["price"].agg(["count", "median"]).reset_index()
        g = g[g["count"] >= 30]
        g["STATE"] = g["state"].str.upper()
        fig = px.choropleth(g, locations="STATE", locationmode="USA-states", color="median", scope="usa",
                            color_continuous_scale="YlOrRd", labels={"median": "Median price (USD)"},
                            hover_name=g["state"].map(lambda s: STATES.get(s, s.upper())), title="Median asking price by state")
        fig.update_geos(bgcolor="rgba(0,0,0,0)", lakecolor="rgba(0,0,0,0)", landcolor="#16223D")
        st.plotly_chart(style(fig, 480))


def performance():
    ui('<div class="title">Model Performance</div><div class="sub">How accurate is it, what drives the price, and where does it struggle?</div>')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² (log price)", FINAL["R² (log price)"])
    c2.metric("Median error", f"{FINAL['Median % error']}%")
    c3.metric("Average error", f"USD {FINAL['MAE (USD)']:,}")
    base = next((r for r in META["comparison"] if r["Model"].startswith("Dummy")), None)
    c4.metric("Guessing the median", f"{base['Median % error']}% error" if base else "n/a")

    st.subheader("Model comparison")
    table = pd.DataFrame(META["comparison"])
    st.dataframe(table, hide_index=True)
    st.plotly_chart(style(px.bar(table, x="Model", y="Median % error", color="Model", text="Median % error",
                                title="Median error (lower is better)").update_layout(showlegend=False), 340))
    a, b = st.columns(2)
    imp = pd.DataFrame({"Feature": list(META["importance"]), "Importance": list(META["importance"].values())})
    imp["Feature"] = imp["Feature"].str.replace("_", " ").str.title()
    a.plotly_chart(style(px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                                title="What drives the price").update_traces(marker_color=AMBER), 460)) 
    bb = pd.DataFrame(META["by_band"])
    b.plotly_chart(style(px.bar(bb, x="band", y="median_err", text="median_err", labels={"band": "Car price band", "median_err": "Median % error"},
                                title="Where the model is more or less accurate").update_traces(marker_color=CYAN), 460))
    st.info("Identical cars stay on one side of the train/test split, and reposted listings were removed using the VIN, "
            "so the scores come from cars the model has genuinely not seen. Cheaper cars have larger percentage errors because a "
            "small dollar mistake is a bigger share of a low price.")


def about():
    ui('<div class="title">About this project</div><div class="sub">Built as an end-to-end machine learning portfolio project.</div>')
    f = pd.DataFrame(META["funnel"], columns=["Step", "Listings"])
    st.plotly_chart(style(px.bar(f.iloc[::-1], x="Listings", y="Step", orientation="h", text="Listings",
                                title="From raw listings to training data").update_traces(marker_color=AMBER, texttemplate="%{text:,}"), 380))
    st.markdown(f"""
**Goal:** estimate the asking price of a used car from its brand, model, age, mileage, condition and location.

**Data:** US Craigslist used vehicle listings (April to May {DATA_YEAR}), scraped by Austin Reese and shared on Kaggle and
[Zenodo](https://zenodo.org/records/10457828) under CC BY 4.0.

**Method:** one listing per car (VIN), removal of salvage cars and impossible prices, a rule for placeholder prices on newer cars,
log-price modelling, rare models grouped as "other", and a strict split so identical cars never appear in both train and test.
XGBoost was compared with a median baseline, Linear Regression and Random Forest.

**Limits:**
- These are asking prices from {DATA_YEAR} in US dollars, not final sale prices, and used car prices moved a lot in 2021.
- Trim level, accident history and seller type are not in the data, so identical-looking cars can still differ in price.
- Rare or exotic cars are less reliable. This is a learning project, not a professional valuation.

Built by **Niyamat ali murtaza ** | [GitHub](https://github.com/niyamat-ali) | [LinkedIn](https://linkedin.com/in/niyamat-ali)
""")


{"🏁 Home": home, "💰 Price Estimator": estimator, "📊 Market Explorer": explorer,
 "🧪 Model Performance": performance, "ℹ️ About": about}[page]()
