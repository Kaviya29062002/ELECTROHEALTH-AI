import json
import math
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# =========================================================
# 1. PROJECT PATHS AND MODEL SCHEMA
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

# NOTE: the CSV dataset is no longer used by the live dashboard.
MODEL_DIR = BASE_DIR / "trained_models"

SOC_MODEL_PATH = MODEL_DIR / "soc_model.pkl"
SOH_MODEL_PATH = MODEL_DIR / "soh_model.pkl"
RUL_MODEL_PATH = MODEL_DIR / "rul_model.pkl"

THREE_JS_PATH = BASE_DIR / "static" / "three.min.js"

# Exact feature names and order used when the models were trained.
FEATURES = [
    "cycle_number",
    "ambient_temperature_c",
    "current_a",
    "load_power_w",
    "operation_time_min",
    "nominal_capacity_ah",
    "voltage_v",
    "temperature_c",
    "internal_resistance_mohm",
    "capacity_ah",
]

# Label, unit, decimals, icon for every model input.
FEATURE_META = {
    "cycle_number": ("Cycle number", "cycles", 0, "🔁"),
    "ambient_temperature_c": ("Ambient temp", "°C", 1, "🌤️"),
    "current_a": ("Current", "A", 2, "🔌"),
    "load_power_w": ("Load power", "W", 2, "💡"),
    "operation_time_min": ("Operation time", "min", 0, "⏱️"),
    "nominal_capacity_ah": ("Nominal capacity", "Ah", 2, "🔋"),
    "voltage_v": ("Voltage", "V", 3, "⚡"),
    "temperature_c": ("Battery temp", "°C", 1, "🌡️"),
    "internal_resistance_mohm": ("Int. resistance", "mΩ", 1, "🧲"),
    "capacity_ah": ("Present capacity", "Ah", 3, "📦"),
}

# =========================================================
# SIMULATION SETTINGS (configurable)
# These ranges are my best guess for a small lithium-ion cell. Run
# `df[FEATURES].describe()` once on your CSV and copy min/max here so the
# simulated inputs stay inside what your models were trained on.
# =========================================================

SENSOR_RANGES = {
    "cycle_number": (0, 1500),
    "ambient_temperature_c": (15.0, 38.0),
    "current_a": (0.5, 4.0),
    "load_power_w": (1.5, 17.0),
    "operation_time_min": (5, 180),
    "nominal_capacity_ah": (2.0, 3.0),
    "voltage_v": (3.0, 4.2),
    "temperature_c": (15.0, 55.0),
    "internal_resistance_mohm": (20.0, 120.0),
    "capacity_ah": (1.2, 3.0),
}

# False = current is always positive (discharge only), the safe default if your
# training data never contained negative current.
ALLOW_CHARGING_STATE = False

MAX_HISTORY = 50
TEMP_WARM_C = 32.0
TEMP_HIGH_C = 40.0


# =========================================================
# 2. STREAMLIT PAGE
# =========================================================

st.set_page_config(
    page_title="ELECTROHEALTH AI | Battery Digital Twin",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
    .stApp {
        background: radial-gradient(ellipse at 50% -10%, #14213a 0%, #0a101d 45%, #070b14 100%);
        color: #edf4ff;
    }
    .block-container { padding-top: 1.2rem; max-width: 1500px; }
    [data-testid="stSidebar"] { background: #0e1626; border-right: 1px solid #263449; }

    .topnav {
        display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
        gap: 14px; padding: 14px 20px; margin-bottom: 14px;
        background: linear-gradient(120deg, rgba(20,32,54,.85), rgba(16,36,48,.85));
        border: 1px solid #2a4054; border-radius: 18px;
        backdrop-filter: blur(10px); box-shadow: 0 10px 30px rgba(0,0,0,.35);
    }
    .brand { display: flex; align-items: center; gap: 14px; }
    .logo {
        width: 46px; height: 46px; border-radius: 13px; display: grid; place-items: center;
        font-size: 24px; background: linear-gradient(145deg, #f0ce8c, #c8902f);
        box-shadow: 0 0 18px rgba(226,185,111,.35);
    }
    .brand h1 { margin: 0; font-size: 22px; color: #f3f7ff; font-weight: 800; }
    .brand p { margin: 2px 0 0; color: #9fb4c9; font-size: 13px; }
    .nav-right { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .pill {
        padding: 7px 13px; border-radius: 999px; font-size: 12px; font-weight: 600;
        background: rgba(255,255,255,.04); border: 1px solid #2d4259; color: #c3d3e4;
    }
    .pill.live { border-color: rgba(226,185,111,.5); color: #f0ce8c; background: rgba(226,185,111,.08); }

    .section-title {
        font-size: 18px; font-weight: 700; color: #eaf3ff; margin: 20px 0 4px;
        display: flex; align-items: center; gap: 10px;
    }
    .section-title::after { content: ""; flex: 1; height: 1px; background: linear-gradient(90deg,#2d4259,transparent); }
    .section-sub { color: #8aa0b8; font-size: 12px; margin-bottom: 12px; }

    div.stButton > button {
        width: 100%; min-height: 52px; border-radius: 12px;
        border: 1px solid #e2b96f; background: linear-gradient(180deg, #f0ce8c, #e2b96f);
        color: #111827; font-weight: 800; letter-spacing: .06em;
        box-shadow: 0 0 22px rgba(226,185,111,.22); transition: all .2s;
    }
    div.stButton > button:hover {
        background: linear-gradient(180deg, #f6d99c, #eec47c); border-color: #f6d99c; color: #111827;
        box-shadow: 0 0 28px rgba(226,185,111,.4);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def html(s: str) -> str:
    """Collapse indented HTML to one line so Markdown never treats it as code."""
    return "".join(line.strip() for line in s.splitlines())


# =========================================================
# 3. LOAD TRAINED MODELS (no CSV is loaded)
# =========================================================

@st.cache_resource
def load_models(soc_path, soh_path, rul_path):
    soc = joblib.load(soc_path)
    soh = joblib.load(soh_path)
    rul = joblib.load(rul_path)
    return soc, soh, rul


required_files = [SOC_MODEL_PATH, SOH_MODEL_PATH, RUL_MODEL_PATH]
missing_files = [str(p) for p in required_files if not p.exists()]
if missing_files:
    st.error("Required trained model files are missing:")
    for filename in missing_files:
        st.code(filename)
    st.stop()

try:
    soc_model, soh_model, rul_model = load_models(
        str(SOC_MODEL_PATH), str(SOH_MODEL_PATH), str(RUL_MODEL_PATH)
    )
except Exception as exc:
    st.error(f"Unable to load the trained models: {exc}")
    st.stop()


# =========================================================
# 4. SIMULATED SENSOR GENERATION + VALIDATION + PREDICTION
# =========================================================

def generate_sensor_reading(rng=None):
    """Create one internally consistent set of SIMULATED sensor values.

    Only the model INPUTS are random. SoC / SoH / RUL always come from the
    trained models. Values are correlated so they look physically plausible.
    """
    rng = rng or np.random.default_rng()
    R = SENSOR_RANGES

    def uni(name):
        lo, hi = R[name]
        return float(rng.uniform(lo, hi))

    cyc_lo, cyc_hi = R["cycle_number"]
    cycle = int(rng.integers(cyc_lo, cyc_hi + 1))
    life = cycle / max(cyc_hi, 1)

    nominal = round(uni("nominal_capacity_ah"), 2)

    fade = 0.25 * (life ** 1.1) * float(rng.uniform(0.7, 1.3))
    capacity = nominal * (1.0 - fade) + float(rng.normal(0, 0.01 * nominal))
    capacity = min(capacity, nominal)

    r_lo, r_hi = R["internal_resistance_mohm"]
    resistance = r_lo + (r_hi - r_lo) * (0.15 + 0.55 * life) * float(rng.uniform(0.85, 1.15))
    resistance += float(rng.normal(0, 1.5))

    ambient = uni("ambient_temperature_c")
    op_time = uni("operation_time_min")

    charging = ALLOW_CHARGING_STATE and float(rng.random()) < 0.35
    current_mag = uni("current_a")
    ohmic_drop = current_mag * resistance / 1000.0
    ocv = 3.0 + 1.2 * float(rng.uniform(0.08, 0.95))
    voltage = ocv + ohmic_drop if charging else ocv - ohmic_drop
    voltage = float(np.clip(voltage, *R["voltage_v"]))

    heat_w = current_mag * ohmic_drop
    temperature = ambient + 5.0 * heat_w + float(rng.uniform(0, 3.0))

    load_power = voltage * current_mag * float(rng.uniform(0.97, 1.03))
    current = -current_mag if charging else current_mag

    reading = {
        "cycle_number": cycle,
        "ambient_temperature_c": ambient,
        "current_a": current,
        "load_power_w": load_power,
        "operation_time_min": op_time,
        "nominal_capacity_ah": nominal,
        "voltage_v": voltage,
        "temperature_c": temperature,
        "internal_resistance_mohm": resistance,
        "capacity_ah": capacity,
    }

    for name in FEATURES:
        lo, hi = R[name]
        if name == "current_a":
            reading[name] = float(np.sign(current) * np.clip(abs(current), lo, hi))
        else:
            reading[name] = float(np.clip(reading[name], lo, hi))
        reading[name] = round(reading[name], FEATURE_META[name][2] + 1)
    reading["cycle_number"] = int(reading["cycle_number"])

    state = "Charging" if charging else "Discharging"
    return reading, state


def validate_reading(reading):
    """Reject missing, non-numeric, non-finite or wildly out-of-range inputs."""
    if not isinstance(reading, dict):
        raise ValueError("Sensor reading must be a dictionary.")
    missing = [f for f in FEATURES if f not in reading]
    if missing:
        raise ValueError(f"Missing sensor fields: {missing}")

    clean = {}
    for name in FEATURES:
        try:
            value = float(reading[name])
        except (TypeError, ValueError):
            raise ValueError(f"Field '{name}' is not numeric: {reading[name]!r}")
        if not math.isfinite(value):
            raise ValueError(f"Field '{name}' is not finite.")
        lo, hi = SENSOR_RANGES[name]
        margin = 0.25 * (hi - lo)
        check = abs(value) if name == "current_a" else value
        if check < lo - margin or check > hi + margin:
            raise ValueError(f"Field '{name}'={value} is outside the allowed range ({lo}..{hi}).")
        clean[name] = int(round(value)) if name == "cycle_number" else value
    return clean


def align_features(model, X):
    """Use the model's own feature order if it recorded one."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        return X
    names = list(names)
    if set(names) != set(FEATURES):
        raise ValueError(
            f"Model expects features {names}, but this dashboard supplies {FEATURES}."
        )
    return X[names]


def run_prediction(reading):
    """Run the EXISTING trained SoC, SoH and RUL models on one reading."""
    clean = validate_reading(reading)
    X_input = pd.DataFrame([clean], columns=FEATURES)

    raw = {}
    for key, model in (("soc", soc_model), ("soh", soh_model), ("rul", rul_model)):
        try:
            value = float(np.asarray(model.predict(align_features(model, X_input))).reshape(-1)[0])
        except Exception as exc:
            raise RuntimeError(f"{key.upper()} model prediction failed: {exc}")
        if not math.isfinite(value):
            raise RuntimeError(f"{key.upper()} model returned a non-finite value.")
        raw[key] = value

    # Raw model values are kept; clamping is display-only.
    return {
        "soc": float(np.clip(raw["soc"], 0, 100)),
        "soh": float(np.clip(raw["soh"], 0, 100)),
        "rul": max(0.0, raw["rul"]),
        "soc_raw": raw["soc"],
        "soh_raw": raw["soh"],
        "rul_raw": raw["rul"],
    }


# =========================================================
# 5. STATUS HELPERS
# =========================================================

OK, WARN, BAD = "#4fd1a5", "#ffc857", "#ff6b5e"


def soh_info(v):
    if v >= 90:
        return "Excellent", "#4fd1a5", "Close to original condition with very little ageing."
    if v >= 80:
        return "Good", "#9bd86a", "Minor capacity fade; healthy for normal use."
    if v >= 70:
        return "Fair", "#ffc857", "Noticeable ageing; keep monitoring the trend."
    if v >= 60:
        return "Degraded", "#ff9f43", "Significant ageing; plan for replacement."
    return "Critical", "#ff5a4d", "Severe degradation; replacement recommended."


def sensor_status(feature, value, reading):
    lo, hi = SENSOR_RANGES[feature]
    frac = (abs(value) - lo) / (hi - lo) if hi > lo else 0.5
    if feature == "temperature_c":
        if value >= TEMP_HIGH_C:
            return "HIGH", BAD
        if value >= TEMP_WARM_C:
            return "WARM", WARN
        return "NORMAL", OK
    if feature == "internal_resistance_mohm":
        if frac > 0.75:
            return "ELEVATED", BAD
        if frac > 0.5:
            return "RISING", WARN
        return "NORMAL", OK
    if feature == "voltage_v":
        if frac < 0.12:
            return "LOW", WARN
        return "NORMAL", OK
    if feature == "current_a":
        if frac > 0.85:
            return "HEAVY LOAD", WARN
        return ("CHARGING" if value < 0 else "DISCHARGE"), OK
    if feature == "capacity_ah":
        ratio = value / max(reading["nominal_capacity_ah"], 1e-6)
        if ratio < 0.8:
            return "FADED", BAD
        if ratio < 0.9:
            return "AGEING", WARN
        return "HEALTHY", OK
    if feature == "cycle_number":
        if frac > 0.8:
            return "HIGH WEAR", WARN
        return "NORMAL", OK
    return "NOMINAL", OK


# =========================================================
# 6. SESSION STATE
# =========================================================

if "latest" not in st.session_state:
    st.session_state.latest = None
if "prev_outputs" not in st.session_state:
    st.session_state.prev_outputs = None
if "history" not in st.session_state:
    st.session_state.history = []
if "run_counter" not in st.session_state:
    st.session_state.run_counter = 0

st.sidebar.title("Battery Controls")
st.sidebar.caption("All sensor values are simulated. No hardware is connected.")
st.sidebar.write(f"Model input features: **{len(FEATURES)}**")
st.sidebar.write(f"Predictions made: **{st.session_state.run_counter}**")
with st.sidebar.expander("Simulation ranges (edit SENSOR_RANGES in code)"):
    st.dataframe(
        pd.DataFrame(
            [(FEATURE_META[f][0], FEATURE_META[f][1], *SENSOR_RANGES[f]) for f in FEATURES],
            columns=["Feature", "Unit", "Min", "Max"],
        ),
        hide_index=True,
        use_container_width=True,
    )
if st.sidebar.button("🗑️ Clear prediction history", use_container_width=True):
    st.session_state.latest = None
    st.session_state.prev_outputs = None
    st.session_state.history = []
    st.session_state.run_counter = 0
    st.rerun()

latest = st.session_state.latest

# =========================================================
# 7. TOP NAVIGATION
# =========================================================

last_ts = latest["timestamp"] if latest else "No prediction yet"
st.markdown(
    html(f"""
    <div class="topnav">
      <div class="brand">
        <div class="logo">🔋</div>
        <div>
          <h1>Battery Health Digital Twin</h1>
          <p>AI-Powered Battery Monitoring · ELECTROHEALTH AI</p>
        </div>
      </div>
      <div class="nav-right">
        <span class="pill live">● Simulated sensor link</span>
        <span class="pill">Last prediction: {last_ts}</span>
      </div>
    </div>
    """),
    unsafe_allow_html=True,
)

# =========================================================
# 8. GET SENSOR DATA BUTTON  (one click = one prediction)
# =========================================================

get_clicked = st.button(
    "⚡  GET SENSOR DATA", key="get_sensor_data", use_container_width=True,
    help="Generates simulated sensor readings and runs your trained SoC, SoH and RUL models.",
)

if get_clicked:
    try:
        with st.spinner("Generating simulated sensor readings and running the trained models…"):
            reading, state = generate_sensor_reading()
            outputs = run_prediction(reading)
        now = datetime.now()
        previous = st.session_state.latest
        st.session_state.prev_outputs = previous["outputs"] if previous else None
        st.session_state.run_counter += 1
        latest = {
            "reading": reading,
            "state": state,
            "outputs": outputs,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "run": st.session_state.run_counter,
        }
        st.session_state.latest = latest
        record = {"Run": latest["run"], "Time": latest["timestamp"], "State": state}
        record.update(reading)
        record.update({"soc": outputs["soc"], "soh": outputs["soh"], "rul": outputs["rul"]})
        st.session_state.history.append(record)
        st.session_state.history = st.session_state.history[-MAX_HISTORY:]
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

# =========================================================
# 9. FULL 3D WORLD (Three.js, embedded, no remote model files)
#    battery + sensor instruments + prediction gauges + 3D charts + 3D table
# =========================================================

STAGE_HTML = r"""
<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:transparent;color:#edf4ff;overflow:hidden;
  font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
#stage{position:relative;width:100%;height:100%;border-radius:20px;overflow:hidden;
  border:1px solid #2a3b52;box-shadow:0 14px 40px rgba(0,0,0,.45);
  background:radial-gradient(ellipse at 50% 36%,#1a2b4d 0%,#0d1527 55%,#070b14 100%)}
canvas{display:block;width:100%;height:100%;touch-action:pan-y;cursor:grab}
canvas:active{cursor:grabbing}
.badge{position:absolute;top:14px;left:14px;padding:6px 12px;border-radius:999px;font-size:11px;
  letter-spacing:.08em;font-weight:700;background:rgba(226,185,111,.12);color:#f0ce8c;
  border:1px solid rgba(226,185,111,.45);backdrop-filter:blur(8px);pointer-events:none}
.tools{position:absolute;top:12px;right:12px;display:flex;gap:8px}
button{font:inherit;font-size:12px;font-weight:600;color:#dbe7f5;cursor:pointer;white-space:nowrap;
  padding:7px 12px;border-radius:10px;background:rgba(14,22,38,.7);
  border:1px solid rgba(255,255,255,.14);backdrop-filter:blur(8px);transition:all .2s}
button:hover{border-color:#e2b96f;color:#f0ce8c}
button.on{border-color:rgba(226,185,111,.7);color:#f0ce8c;background:rgba(226,185,111,.12)}
.views{position:absolute;left:50%;bottom:12px;transform:translateX(-50%);display:flex;gap:6px;
  max-width:calc(100% - 24px);overflow-x:auto;padding:2px}
.flt{position:absolute;left:0;top:0;transform:translate(-50%,-125%);pointer-events:none;
  padding:5px 10px;border-radius:10px;font-size:11px;white-space:nowrap;line-height:1.25;
  background:rgba(14,22,38,.66);backdrop-filter:blur(8px);border:1px solid rgba(226,185,111,.38);
  box-shadow:0 4px 14px rgba(0,0,0,.35);display:none}
.flt span{display:block;color:#9fb3c9;font-size:9px;letter-spacing:.08em;text-transform:uppercase}
.flt b{font-size:13px;color:#f6f9ff}
.empty{position:absolute;left:50%;top:15%;transform:translateX(-50%);display:none;
  max-width:86%;text-align:center;padding:10px 18px;border-radius:12px;font-size:14px;
  background:rgba(12,20,36,.78);border:1px solid rgba(226,185,111,.4);color:#e6eef8;
  backdrop-filter:blur(8px);pointer-events:none}
.nogl{position:absolute;inset:0;display:none;align-items:center;justify-content:center;text-align:center;
  padding:30px;color:#c3d3e4;font-size:14px;background:rgba(7,11,20,.55)}
@media(max-width:620px){.hs{display:none!important}.badge{font-size:9px;padding:5px 9px}
  button{padding:6px 8px;font-size:11px}}
</style>
__THREE_TAG__
</head>
<body>
<div id="stage">
  <canvas id="c"></canvas>
  <div class="badge">● SIMULATED SENSOR DATA</div>
  <div class="tools">
    <button id="reset" title="Reset camera to the overview">⟲ Reset view</button>
    <button id="auto" class="on" title="Toggle gentle camera sway">⟳ Sway</button>
  </div>
  <div id="labels"></div>
  <div class="empty" id="empty">Click <b>GET SENSOR DATA</b> to generate the first prediction.</div>
  <div class="nogl" id="nogl">3D view unavailable: WebGL or Three.js could not be loaded.<br>
    Place three.min.js in the static/ folder and use a WebGL-capable browser.</div>
  <div class="views" id="views">
    <button data-v="overview">Overview</button>
    <button data-v="battery">Battery</button>
    <button data-v="sensors">Sensors</button>
    <button data-v="predictions">Predictions</button>
    <button data-v="analytics">Analytics</button>
  </div>
</div>
<script>
(function(){
"use strict";
const P=__PAYLOAD__;
const $=id=>document.getElementById(id);
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const ease=k=>1-Math.pow(1-k,3);
const FONT='Inter,system-ui,Arial,sans-serif';
const stage=$('stage');
const F=P.features,M=P.meta,H=P.history||[];
const O=P.outputs||{soc:0,soh:0,rul:0},PV=P.prev||O,I=P.inputs||{};

function socInfo(s){if(s>=80)return{l:'High charge',c:'#ffd36e'};if(s>=50)return{l:'Moderate charge',c:'#ffc857'};
  if(s>=20)return{l:'Low charge',c:'#ffa53d'};return{l:'Critical: recharge soon',c:'#ff5a4d'};}
function sohInfo(h){if(h>=90)return{l:'Excellent',c:'#4fd1a5'};if(h>=80)return{l:'Good',c:'#9bd86a'};
  if(h>=70)return{l:'Fair',c:'#ffc857'};if(h>=60)return{l:'Degraded',c:'#ff9f43'};return{l:'Critical',c:'#ff5a4d'};}
function niceMax(m){const p=Math.pow(10,Math.floor(Math.log10(m)));const s=p/2;return Math.ceil(m*1.1/s)*s;}

if(!P.has_data)$('empty').style.display='block';

function hasWebGL(){try{const c=document.createElement('canvas');
  return !!(window.WebGLRenderingContext&&(c.getContext('webgl')||c.getContext('experimental-webgl')));}catch(e){return false;}}

function init3D(){
  const canvas=$('c');
  const renderer=new THREE.WebGLRenderer({canvas:canvas,antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
  renderer.outputEncoding=THREE.sRGBEncoding;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.15;
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();$('nogl').style.display='flex';});

  const scene=new THREE.Scene();
  scene.fog=new THREE.Fog(0x070b14,55,115);
  const camera=new THREE.PerspectiveCamera(38,1,0.1,200);

  /* ---------- procedural studio environment (metal reflections, no files) ---------- */
  const pmrem=new THREE.PMREMGenerator(renderer);
  const env=new THREE.Scene();
  env.add(new THREE.Mesh(new THREE.SphereGeometry(50,32,16),new THREE.MeshBasicMaterial({color:0x0b1426,side:THREE.BackSide})));
  function envPanel(w,h,pos,col,k){const m=new THREE.Mesh(new THREE.PlaneGeometry(w,h),
    new THREE.MeshBasicMaterial({color:new THREE.Color(col).multiplyScalar(k),side:THREE.DoubleSide}));
    m.position.set(pos[0],pos[1],pos[2]);m.lookAt(0,0,0);env.add(m);}
  envPanel(30,10,[0,22,10],0xffffff,3);envPanel(10,30,[-25,5,5],0xffc766,2.5);
  envPanel(10,30,[25,5,-5],0x6fa8ff,2);envPanel(30,6,[0,-8,25],0xffffff,1.2);
  scene.environment=pmrem.fromScene(env,0.04).texture;

  scene.add(new THREE.HemisphereLight(0x8fb0ff,0x1a1208,0.55));
  const key=new THREE.DirectionalLight(0xffd9a0,1.4);key.position.set(8,14,10);scene.add(key);
  const rim=new THREE.PointLight(0x5f9bff,1.1,40);rim.position.set(-8,4,-4);scene.add(rim);
  const core=new THREE.PointLight(0xffc857,1,9);core.position.set(0,1.5,0);scene.add(core);

  /* ---------- shared helpers ---------- */
  const metal=new THREE.MeshStandardMaterial({color:0x8d98a8,metalness:1,roughness:.28});
  const gold=new THREE.MeshStandardMaterial({color:0xe0b04a,metalness:1,roughness:.22});
  const dark=new THREE.MeshStandardMaterial({color:0x1a2231,metalness:.9,roughness:.4});
  const goldGlow=new THREE.MeshStandardMaterial({color:0xe2b96f,emissive:0xe2b96f,emissiveIntensity:.6,metalness:.8,roughness:.3});
  function mk(parent,geo,mat,x,y,z){const m=new THREE.Mesh(geo,mat);m.position.set(x||0,y||0,z||0);parent.add(m);return m;}
  function box(w,h,d,x,y,z,mat){return mk(scene,new THREE.BoxGeometry(w,h,d),mat,x,y,z);}
  function rr(g,x,y,w,h,r){g.beginPath();g.moveTo(x+r,y);g.arcTo(x+w,y,x+w,y+h,r);g.arcTo(x+w,y+h,x,y+h,r);
    g.arcTo(x,y+h,x,y,r);g.arcTo(x,y,x+w,y,r);g.closePath();}
  function livePanel(w,h,cw,ch){
    const c=document.createElement('canvas');c.width=cw;c.height=ch;const g=c.getContext('2d');
    const tex=new THREE.CanvasTexture(c);tex.encoding=THREE.sRGBEncoding;tex.anisotropy=4;
    const mesh=new THREE.Mesh(new THREE.PlaneGeometry(w,h),new THREE.MeshBasicMaterial({map:tex,transparent:true,
      depthWrite:false,side:THREE.DoubleSide,toneMapped:false,fog:false}));
    mesh.renderOrder=8;
    return{mesh:mesh,draw:function(fn){g.clearRect(0,0,cw,ch);g.textAlign='left';g.textBaseline='alphabetic';fn(g,cw,ch);tex.needsUpdate=true;}};}
  function panelMesh(w,h,cw,ch,fn){const p=livePanel(w,h,cw,ch);p.draw(fn);return p.mesh;}
  function cardBg(g,w,h,a){rr(g,4,4,w-8,h-8,24);g.fillStyle='rgba(12,20,36,'+(a||.8)+')';g.fill();
    g.lineWidth=3;g.strokeStyle='rgba(226,185,111,.5)';g.stroke();}
  function header(txt,sub,x,y,z){const m=panelMesh(5.6,.9,560,90,function(g,cw){g.textAlign='center';
    g.fillStyle='#f0ce8c';g.font='800 34px '+FONT;g.fillText(txt,cw/2,40);
    g.fillStyle='#8aa0b8';g.font='500 20px '+FONT;g.fillText(sub,cw/2,72);});
    m.position.set(x,y,z);scene.add(m);}

  const grow=[]; /* things that scale up from zero when the scene loads */

  /* ---------- floor ---------- */
  const floor=new THREE.Mesh(new THREE.CircleGeometry(48,128),
    new THREE.MeshStandardMaterial({color:0x090f1c,metalness:.85,roughness:.45}));
  floor.rotation.x=-Math.PI/2;floor.position.y=-0.02;scene.add(floor);
  const grid=new THREE.GridHelper(96,48,0x2a4066,0x16233a);grid.position.y=0.002;
  grid.material.transparent=true;grid.material.opacity=.45;scene.add(grid);
  [3.2,5,7].forEach((r,i)=>{const m=new THREE.Mesh(new THREE.RingGeometry(r,r+0.015,128),
    new THREE.MeshBasicMaterial({color:0x3c5a8a,transparent:true,opacity:.34-i*.08,side:THREE.DoubleSide,fog:false}));
    m.rotation.x=-Math.PI/2;m.position.y=0.004;scene.add(m);});

  /* =====================================================
     A. BATTERY (centre)
  ===================================================== */
  box(5.9,0.2,2.9,0,0.1,0,dark);box(6.05,0.06,3.05,0,0.03,0,metal);
  [[-1,-1],[-1,1],[1,-1],[1,1]].forEach(p=>box(.14,2.7,.14,p[0]*2.75,1.55,p[1]*1.25,metal));
  [-1,1].forEach(s=>{box(.18,2.5,2.3,s*2.84,1.55,0,metal);box(5.6,.1,.12,0,2.92,s*1.25,metal);box(.12,.1,2.5,s*2.75,2.92,0,metal);});

  const glassGeo=new THREE.BoxGeometry(5.5,2.7,2.5);
  const glass=new THREE.Mesh(glassGeo,new THREE.MeshPhysicalMaterial({color:0xaec6e8,metalness:0,roughness:.05,
    transparent:true,opacity:.13,clearcoat:1,clearcoatRoughness:.05,depthWrite:false,side:THREE.DoubleSide}));
  glass.position.y=1.55;glass.renderOrder=5;scene.add(glass);
  const edges=new THREE.LineSegments(new THREE.EdgesGeometry(glassGeo),
    new THREE.LineBasicMaterial({color:0xe2b96f,transparent:true,opacity:.7}));
  edges.position.y=1.55;scene.add(edges);

  function sprite(txt,col){const c=document.createElement('canvas');c.width=c.height=128;const g=c.getContext('2d');
    g.fillStyle='rgba(10,16,28,.85)';g.beginPath();g.arc(64,64,52,0,Math.PI*2);g.fill();
    g.lineWidth=6;g.strokeStyle=col;g.stroke();g.fillStyle=col;g.font='bold 78px Arial';g.textAlign='center';
    g.textBaseline='middle';g.fillText(txt,64,68);
    const s=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c),depthTest:false,transparent:true,fog:false}));
    s.scale.set(.55,.55,1);return s;}
  [{x:2.84,mat:gold,col:'#ffc857',t:'+'},{x:-2.84,mat:metal,col:'#6fb4ff',t:'−'}].forEach(T=>{
    box(.5,.12,1.0,T.x,2.97,0,dark);
    const post=new THREE.Mesh(new THREE.CylinderGeometry(.26,.26,.5,6),T.mat);post.position.set(T.x,3.28,0);scene.add(post);
    const ring=new THREE.Mesh(new THREE.TorusGeometry(.3,.04,10,32),new THREE.MeshStandardMaterial({color:T.col,emissive:T.col,emissiveIntensity:.8}));
    ring.rotation.x=Math.PI/2;ring.position.set(T.x,3.06,0);scene.add(ring);
    const sp=sprite(T.t,T.col);sp.position.set(T.x,3.95,0);scene.add(sp);});

  const shellMat=new THREE.MeshPhysicalMaterial({color:0x7f98bb,metalness:.55,roughness:.22,transparent:true,
    opacity:.36,clearcoat:.8,depthWrite:false,emissive:0xff3b2e,emissiveIntensity:0});
  const fillMat=new THREE.MeshStandardMaterial({color:0xffc857,emissive:0xffc857,emissiveIntensity:.9,
    transparent:true,opacity:.92,roughness:.35,metalness:.1});
  const shellGeo=new THREE.CylinderGeometry(.42,.42,2.5,40);
  const fillGeo=new THREE.CylinderGeometry(.33,.33,2.3,32);fillGeo.translate(0,1.15,0);
  const capGeo=new THREE.CylinderGeometry(.18,.18,.1,24);
  const fills=[],cellXZ=[];
  for(let r=0;r<2;r++)for(let i=0;i<5;i++){
    const x=(i-2)*0.98,z=r?0.62:-0.62;cellXZ.push([x,z]);
    const sh=new THREE.Mesh(shellGeo,shellMat);sh.position.set(x,1.45,z);sh.renderOrder=3;scene.add(sh);
    const f=new THREE.Mesh(fillGeo,fillMat);f.position.set(x,0.3,z);f.scale.y=0.001;scene.add(f);fills.push(f);
    const cap=new THREE.Mesh(capGeo,gold);cap.position.set(x,2.76,z);scene.add(cap);}
  [-0.62,0.62].forEach(z=>box(4.1,.05,.12,0,2.84,z,gold));

  box(4.6,.1,.06,0,.1,1.46,new THREE.MeshStandardMaterial({color:0x0a1120,metalness:.8,roughness:.4}));
  const barGeo=new THREE.BoxGeometry(4.5,.07,.06);barGeo.translate(2.25,0,0);
  const barMat=new THREE.MeshStandardMaterial({color:0xffc857,emissive:0xffc857,emissiveIntensity:1.2});
  const bar=new THREE.Mesh(barGeo,barMat);bar.position.set(-2.25,.1,1.5);bar.scale.x=0.001;scene.add(bar);

  const ringBg=new THREE.Mesh(new THREE.TorusGeometry(3.7,.03,10,160),new THREE.MeshBasicMaterial({color:0x2a3d58,transparent:true,opacity:.7,fog:false}));
  ringBg.rotation.x=-Math.PI/2;ringBg.position.y=.04;scene.add(ringBg);
  const ringMat=new THREE.MeshStandardMaterial({color:0x4fd1a5,emissive:0x4fd1a5,emissiveIntensity:.9});
  const ringArc=new THREE.Mesh(new THREE.TorusGeometry(3.7,.06,12,160,0.001),ringMat);
  ringArc.rotation.x=-Math.PI/2;ringArc.position.y=.05;scene.add(ringArc);
  let lastArc=-1;

  /* energy particles */
  const gc=document.createElement('canvas');gc.width=gc.height=64;const gg=gc.getContext('2d');
  const grd=gg.createRadialGradient(32,32,0,32,32,32);grd.addColorStop(0,'rgba(255,255,255,1)');
  grd.addColorStop(.35,'rgba(255,255,255,.55)');grd.addColorStop(1,'rgba(255,255,255,0)');gg.fillStyle=grd;gg.fillRect(0,0,64,64);
  const glowTex=new THREE.CanvasTexture(gc);
  function makeP(n,size){const geo=new THREE.BufferGeometry();const pos=new Float32Array(n*3);
    geo.setAttribute('position',new THREE.BufferAttribute(pos,3));
    const mat=new THREE.PointsMaterial({size:size,map:glowTex,color:0xffc857,transparent:true,depthWrite:false,
      blending:THREE.AdditiveBlending,sizeAttenuation:true,fog:false});
    const p=new THREE.Points(geo,mat);p.frustumCulled=false;scene.add(p);return{p:p,geo:geo,pos:pos,mat:mat,n:n};}
  const CP=makeP(150,.1),RP=makeP(70,.13);
  const ct=[],cs=[],cx=[],cz=[],rt=[],rs=[],rz=[];
  for(let i=0;i<CP.n;i++){const c=cellXZ[i%cellXZ.length];ct.push(Math.random());cs.push(.25+Math.random()*.5);
    cx.push(c[0]+(Math.random()-.5)*.4);cz.push(c[1]+(Math.random()-.5)*.4);}
  for(let i=0;i<RP.n;i++){rt.push(Math.random());rs.push(.18+Math.random()*.2);rz.push((Math.random()-.5)*.25);}

  /* floating HTML labels around the battery */
  const labelsEl=$('labels');
  const L=[
    {k:'voltage_v',n:'Voltage',a:[2.84,4.15,0]},{k:'current_a',n:'Current',a:[0,3.75,0]},
    {k:'temperature_c',n:'Cell temp',a:[-3.3,1.7,1.3]},{k:'capacity_ah',n:'Capacity',a:[3.3,1.2,1.3],c:'hs'},
    {k:'cycle_number',n:'Cycle',a:[-2.84,4.15,0],c:'hs'},{k:'__soc',n:'SoC',a:[0,.2,1.75]},{k:'__soh',n:'SoH',a:[0,.2,-3.75]}];
  L.forEach(o=>{o.v=new THREE.Vector3(o.a[0],o.a[1],o.a[2]);o.el=document.createElement('div');o.el.className='flt'+(o.c?' '+o.c:'');
    let val='—';
    if(P.has_data){if(o.k==='__soc')val=O.soc.toFixed(1)+' %';else if(o.k==='__soh')val=O.soh.toFixed(1)+' %';
      else val=Number(I[o.k]).toFixed(M[o.k].d)+' '+M[o.k].u;}
    o.el.innerHTML='<span>'+o.n+'</span><b>'+val+'</b>';
    if(P.has_data)o.el.style.display='block';labelsEl.appendChild(o.el);});

  /* =====================================================
     B. SENSOR INSTRUMENT WALL (behind the battery)
  ===================================================== */
  header('SIMULATED SENSOR INPUTS','Model input features · Simulated Sensor Data',0,5.4,-11.2);
  const glassMat=new THREE.MeshPhysicalMaterial({color:0xaec6e8,metalness:0,roughness:.05,transparent:true,
    opacity:.18,clearcoat:1,depthWrite:false,side:THREE.DoubleSide});
  const unitBox=new THREE.BoxGeometry(1,1,1);unitBox.translate(0,.5,0);
  const nS=F.length;
  F.forEach(function(k,idx){
    const a=-0.95+1.9*idx/(nS-1);
    const g=new THREE.Group();g.position.set(10.5*Math.sin(a),0,-10.5*Math.cos(a));g.rotation.y=-a;scene.add(g);
    const st=P.has_data?P.status[k]:['STANDBY','#6f86a3'];
    const lo=M[k].lo,hi=M[k].hi;
    const norm=v=>clamp((Math.abs(Number(v))-lo)/(hi-lo),0,1);
    const pct=P.has_data?norm(I[k]):0;

    mk(g,new THREE.BoxGeometry(2.4,.14,1.3),dark,0,.07,0);
    mk(g,new THREE.BoxGeometry(2.4,.03,.04),goldGlow,0,.15,.64);

    /* glass tube gauge */
    mk(g,new THREE.CylinderGeometry(.3,.3,2.6,32,1,true),glassMat,-.8,1.44,0).renderOrder=4;
    mk(g,new THREE.CylinderGeometry(.33,.33,.06,32),gold,-.8,.17,0);
    mk(g,new THREE.CylinderGeometry(.33,.33,.06,32),gold,-.8,2.74,0);
    const fg=new THREE.CylinderGeometry(.21,.21,2.4,24);fg.translate(0,1.2,0);
    const fm=new THREE.MeshStandardMaterial({color:st[1],emissive:st[1],emissiveIntensity:.7,transparent:true,opacity:.92});
    const fill=mk(g,fg,fm,-.8,.2,0);fill.scale.y=.001;grow.push({m:fill,h:pct});

    /* 3D history bars (last 10 runs, normalised to the sensor range) */
    mk(g,new THREE.PlaneGeometry(1.2,2.4),new THREE.MeshBasicMaterial({color:0x1a2a44,transparent:true,opacity:.4,
      side:THREE.DoubleSide,depthWrite:false,fog:false}),.3,1.34,-.14);
    const hv=H.slice(-10);
    hv.forEach(function(r,i){
      const last=i===hv.length-1;
      const bm=new THREE.MeshStandardMaterial({color:last?st[1]:0xc9954a,emissive:last?st[1]:0xc9954a,
        emissiveIntensity:last?.7:.25,metalness:.4,roughness:.4});
      const b=mk(g,unitBox,bm,-.2+i*.105,.14,0);b.scale.set(.075,.001,.14);
      grow.push({m:b,h:Math.max(.04,norm(r[k])*2.2)});});

    /* floating readout panel */
    const pm=panelMesh(2.4,1.2,576,288,function(c,w,h){
      cardBg(c,w,h,.82);
      c.fillStyle='#9fb3c9';c.font='600 24px '+FONT;c.fillText(M[k].l.toUpperCase(),24,46);
      c.font='700 20px '+FONT;const tw=c.measureText(st[0]).width;
      rr(c,w-tw-52,20,tw+28,34,17);c.lineWidth=2;c.strokeStyle=st[1];c.stroke();c.fillStyle=st[1];c.fillText(st[0],w-tw-38,44);
      const vs=P.has_data?Number(I[k]).toFixed(M[k].d):'—';
      c.fillStyle='#f6f9ff';c.font='800 70px '+FONT;c.fillText(vs,24,130);
      const vw=c.measureText(vs).width;c.font='600 26px '+FONT;c.fillStyle='#8fa6bf';c.fillText(M[k].u,24+vw+10,130);
      rr(c,24,156,w-48,14,7);c.fillStyle='#1c2a3e';c.fill();
      if(pct>0.01){rr(c,24,156,Math.max(14,(w-48)*pct),14,7);c.fillStyle='#e2b96f';c.fill();}
      c.fillStyle='#70859c';c.font='500 18px '+FONT;c.fillText(String(lo),24,196);c.textAlign='right';c.fillText(String(hi),w-24,196);c.textAlign='left';
      c.fillText('Simulated · '+(P.has_data?P.timestamp.slice(11):'no data yet')+' · last '+Math.min(H.length,10)+' runs',24,244);});
    pm.position.set(0,3.55,0);g.add(pm);
  });

  /* =====================================================
     C. PREDICTION GAUGES (in front of the battery)
  ===================================================== */
  header('MODEL PREDICTIONS','Outputs of your trained SoC, SoH and RUL models',0,4.7,6.5);
  const ringBgMat=new THREE.MeshStandardMaterial({color:0x22324a,metalness:.6,roughness:.5});
  const trackMat=new THREE.MeshStandardMaterial({color:0x1a2740,metalness:.6,roughness:.4});
  const fgeo=new THREE.BoxGeometry(3,.2,.3);fgeo.translate(1.5,0,0);
  const gauges=[];

  function makeGauge(x,c){
    const g=new THREE.Group();g.position.set(x,0,6.5);scene.add(g);
    mk(g,new THREE.CylinderGeometry(1.75,1.85,.18,64),dark,0,.09,0);
    mk(g,new THREE.TorusGeometry(1.8,.025,8,96),goldGlow,0,.19,0).rotation.x=Math.PI/2;
    mk(g,new THREE.TorusGeometry(1.2,.1,16,96),ringBgMat,0,2.4,0);
    const arcMat=new THREE.MeshStandardMaterial({color:0xe2b96f,emissive:0xe2b96f,emissiveIntensity:.9,side:THREE.DoubleSide});
    const arc=new THREE.Mesh(new THREE.TorusGeometry(1.2,.14,16,96,.001),arcMat);
    arc.position.set(0,2.4,0);arc.rotation.z=Math.PI/2;arc.scale.y=-1;g.add(arc);  /* starts at top, clockwise */
    const panel=livePanel(2.1,1.5,420,300);panel.mesh.position.set(0,2.4,.05);g.add(panel.mesh);

    mk(g,new THREE.BoxGeometry(3.04,.18,.28),trackMat,0,.28,1.05);
    const fillM=new THREE.Mesh(fgeo,new THREE.MeshStandardMaterial({color:0xe2b96f,emissive:0xe2b96f,emissiveIntensity:.8}));
    fillM.position.set(-1.5,.28,1.05);g.add(fillM);
    let usedM=null;
    if(c.kind==='rul'){usedM=new THREE.Mesh(fgeo,new THREE.MeshStandardMaterial({color:0x3b4f6b,metalness:.5,roughness:.5}));
      usedM.position.set(-1.5,.28,1.05);g.add(usedM);}

    const cap=panelMesh(3.4,.5,680,100,function(t,w,h){
      t.textAlign='center';t.fillStyle='#a9bdd2';t.font='500 24px '+FONT;t.fillText(c.caption,w/2,58);});
    cap.position.set(0,.82,1.45);g.add(cap);

    const o={v:c.v0,tv:c.v1,f:c.f0,tf:c.f1,lastF:-1,lastV:-1e9,
      step:function(k){
        this.v+=(this.tv-this.v)*k;this.f+=(this.tf-this.f)*k;
        const col=c.color(this.v);
        if(Math.abs(this.f-this.lastF)>0.002){this.lastF=this.f;
          arc.geometry.dispose();arc.geometry=new THREE.TorusGeometry(1.2,.14,16,96,Math.max(.001,Math.PI*2*clamp(this.f,0,1)));}
        arcMat.color.set(col);arcMat.emissive.set(col);
        if(c.kind==='rul'){usedM.scale.x=Math.max(.001,1-this.f);fillM.position.x=-1.5+3*(1-this.f);fillM.scale.x=Math.max(.001,this.f);}
        else{fillM.scale.x=Math.max(.001,this.f);fillM.material.color.set(col);fillM.material.emissive.set(col);}
        if(Math.abs(this.v-this.lastV)>0.03||this.lastV===-1e9){this.lastV=this.v;
          panel.draw(function(t,w,h){
            t.textAlign='center';t.fillStyle='#9fb3c9';t.font='700 22px '+FONT;t.fillText(c.title,w/2,64);
            t.fillStyle='#f6f9ff';t.font='800 88px '+FONT;t.fillText(P.has_data?o.v.toFixed(c.dec):'—',w/2,168);
            t.fillStyle='#8fa6bf';t.font='600 28px '+FONT;t.fillText(c.unit,w/2,208);
            t.fillStyle=P.has_data?col:'#6f86a3';t.font='700 26px '+FONT;t.fillText(P.has_data?c.status(o.tv):'Awaiting data',w/2,260);});}
      }};
    gauges.push(o);
  }
  const rulFrac=P.has_data?clamp(P.rul_progress,0,1):0;
  makeGauge(-4.8,{kind:'soc',title:'STATE OF CHARGE',unit:'%',dec:1,v0:P.has_data?PV.soc:0,v1:P.has_data?O.soc:0,
    f0:P.has_data?PV.soc/100:0,f1:P.has_data?O.soc/100:0,color:v=>socInfo(v).c,status:v=>socInfo(v).l,
    caption:'Predicted remaining charge · drives the cell fill'});
  makeGauge(0,{kind:'soh',title:'STATE OF HEALTH',unit:'%',dec:1,v0:P.has_data?PV.soh:0,v1:P.has_data?O.soh:0,
    f0:P.has_data?PV.soh/100:0,f1:P.has_data?O.soh/100:0,color:v=>sohInfo(v).c,status:v=>sohInfo(v).l,
    caption:P.has_data?P.soh_text:'Predicted battery health'});
  makeGauge(4.8,{kind:'rul',title:'REMAINING USEFUL LIFE',unit:'cycles',dec:0,v0:P.has_data?PV.rul:0,v1:P.has_data?O.rul:0,
    f0:0,f1:rulFrac,color:v=>'#e2b96f',status:v=>'Estimated cycles remaining',
    caption:P.has_data?('Cycle '+I.cycle_number+' used · +'+Math.round(O.rul)+' remaining'):'Cycles remaining'});

  /* =====================================================
     D. 3D BAR CHARTS + 3D HISTORY TABLE (analytics)
  ===================================================== */
  header('ANALYTICS','Real model runs from this session · Simulated Sensor Data',0,3.7,15);
  const HV=H.slice(-20);

  function chart3D(x,title,key,unit,fixedMax,colorFn,dec){
    const vals=HV.map(r=>Number(r[key])),runs=HV.map(r=>r.run);
    const g=new THREE.Group();g.position.set(x,0,15);scene.add(g);
    mk(g,new THREE.BoxGeometry(5.4,.14,2.4),dark,0,.07,0);
    mk(g,new THREE.BoxGeometry(5.4,.03,.04),goldGlow,0,.15,1.19);
    const ymax=fixedMax||niceMax(Math.max(1,...vals));
    const wall=panelMesh(5,2.8,1000,560,function(c,w,h){
      cardBg(c,w,h,.72);
      c.fillStyle='#eaf3ff';c.font='700 30px '+FONT;c.fillText(title,34,52);
      c.fillStyle='#8fa6bf';c.font='500 22px '+FONT;c.fillText('('+unit+')',34+c.measureText(title).width+12,52);
      for(let i=0;i<=4;i++){const yy=490-i*105;c.strokeStyle='rgba(120,150,190,.22)';c.lineWidth=2;
        c.beginPath();c.moveTo(90,yy);c.lineTo(970,yy);c.stroke();
        c.fillStyle='#8fa6bf';c.font='500 20px '+FONT;c.textAlign='right';
        c.fillText((ymax*i/4).toFixed(ymax>=10?0:1),80,yy+7);c.textAlign='left';}
      if(!vals.length){c.textAlign='center';c.fillStyle='#a8bdcf';c.font='500 26px '+FONT;
        c.fillText('Click GET SENSOR DATA to generate the first prediction.',w/2,300);}
    });
    wall.position.set(0,1.19,-1.05);g.add(wall);

    const n=vals.length,slot=4.3/Math.max(n,8),x0=-2.0;
    vals.forEach(function(v,i){
      const cxp=x0+slot*(i+.5),h=clamp(v/ymax,0,1)*2.1,last=i===n-1,col=colorFn(v);
      const mat=new THREE.MeshStandardMaterial({color:col,emissive:col,emissiveIntensity:last?.9:.35,metalness:.3,roughness:.35});
      const b=mk(g,unitBox,mat,cxp,.14,-.35);b.scale.set(slot*.62,.001,.7);
      const item={m:b,h:h};
      if(last){const tag=panelMesh(1.1,.42,220,84,function(c,w,hh){rr(c,4,4,w-8,hh-8,18);c.fillStyle='rgba(12,20,36,.88)';c.fill();
        c.lineWidth=2;c.strokeStyle=col;c.stroke();c.textAlign='center';c.fillStyle='#f6f9ff';c.font='800 34px '+FONT;
        c.fillText(v.toFixed(dec),w/2,54);});
        tag.position.set(cxp,.44,-.35);g.add(tag);item.tag=tag;item.base=.14;}
      grow.push(item);});
    if(n){const step=Math.ceil(n/10);
      const lab=panelMesh(5,.34,1000,68,function(c,w,h){c.textAlign='center';c.fillStyle='#9fb3c9';c.font='600 26px '+FONT;
        runs.forEach(function(r,i){if(i%step===0||i===n-1)c.fillText('#'+r,500+(x0+slot*(i+.5))*200,44);});});
      lab.rotation.x=-Math.PI/2;lab.position.set(0,.16,.85);g.add(lab);}
  }
  chart3D(-6.6,'Predicted SoC','soc','%',100,v=>socInfo(v).c,1);
  chart3D(0,'Predicted SoH','soh','%',100,v=>sohInfo(v).c,1);
  chart3D(6.6,'Predicted RUL','rul','cycles',0,v=>'#6fb4ff',0);

  const TC=[['RUN',60,r=>'#'+r.run],['TIME',150,r=>r.time.slice(11)],['STATE',150,r=>r.state],
    ['CYCLE',110,r=>r.cycle_number],['VOLT (V)',140,r=>Number(r.voltage_v).toFixed(3)],
    ['CURR (A)',140,r=>Number(r.current_a).toFixed(2)],['TEMP (°C)',140,r=>Number(r.temperature_c).toFixed(1)],
    ['SoC (%)',130,r=>r.soc.toFixed(1),'soc'],['SoH (%)',130,r=>r.soh.toFixed(1),'soh'],['RUL (cyc)',140,r=>String(Math.round(r.rul))]];
  const table=panelMesh(14,3.6,1400,360,function(c,w,h){
    cardBg(c,w,h,.8);
    c.fillStyle='#f0ce8c';c.font='800 28px '+FONT;c.fillText('RECENT PREDICTION HISTORY',40,52);
    c.fillStyle='#8aa0b8';c.font='500 20px '+FONT;c.fillText('Simulated inputs + trained-model outputs · latest first',470,52);
    let xx=40;const xs=[];
    TC.forEach(function(col){xs.push(xx);c.fillStyle='#9fb3c9';c.font='700 19px '+FONT;c.fillText(col[0],xx,106);xx+=col[1];});
    c.strokeStyle='rgba(226,185,111,.35)';c.lineWidth=2;c.beginPath();c.moveTo(40,120);c.lineTo(w-40,120);c.stroke();
    if(!H.length){c.textAlign='center';c.fillStyle='#a8bdcf';c.font='500 26px '+FONT;
      c.fillText('Click GET SENSOR DATA to generate the first prediction.',w/2,230);return;}
    H.slice(-6).reverse().forEach(function(r,ri){const yy=156+ri*34;
      TC.forEach(function(col,ci){let colr='#e6eef8';
        if(col[3]==='soc')colr=socInfo(r.soc).c;if(col[3]==='soh')colr=sohInfo(r.soh).c;
        if(ci===2)colr=r.state==='Charging'?'#6fb4ff':'#ffc857';
        c.fillStyle=colr;c.font='600 23px '+FONT;c.fillText(String(col[2](r)),xs[ci],yy);});});
  });
  table.position.set(0,6.4,9);scene.add(table);

  /* =====================================================
     E. CAMERA: orbit, zoom, pinch, view presets
  ===================================================== */
  let W=1,H_=1,aspect=1,auto=true,dragging=false,active='overview',swayA=0;
  const PRE={
    overview:   {tx:0,ty:1.5,tz:3,   th:.35,ph:1.08,r:36},
    battery:    {tx:0,ty:1.7,tz:0,   th:.6, ph:1.2, r:12},
    sensors:    {tx:0,ty:2.2,tz:-8,  th:0,  ph:1.15,r:24},
    predictions:{tx:0,ty:1.8,tz:6.5, th:0,  ph:1.2, r:13},
    analytics:  {tx:0,ty:3,  tz:13,  th:0,  ph:1.25,r:21}};
  const cur={tx:0,ty:1.5,tz:3,th:.35,ph:1.08,r:36},tgt=Object.assign({},cur);
  const rEff=n=>Math.min(60,PRE[n].r*Math.max(1,1.6/aspect));
  const btns=Array.from(document.querySelectorAll('#views button'));
  function setActive(n){active=n;btns.forEach(b=>b.classList.toggle('on',b.dataset.v===n));}
  function save(){try{sessionStorage.setItem('bht_cam3',JSON.stringify({n:active,a:auto,t:tgt}));}catch(e){}}
  function go(n,instant){const p=PRE[n];
    const turns=Math.round((cur.th-p.th)/(2*Math.PI));
    tgt.tx=p.tx;tgt.ty=p.ty;tgt.tz=p.tz;tgt.th=p.th+turns*2*Math.PI;tgt.ph=p.ph;tgt.r=rEff(n);
    if(instant)Object.assign(cur,tgt);setActive(n);save();}
  function resize(){W=stage.clientWidth||1;H_=stage.clientHeight||1;aspect=W/H_;
    renderer.setSize(W,H_,false);camera.aspect=aspect;camera.updateProjectionMatrix();
    if(active&&PRE[active])tgt.r=rEff(active);}
  if(window.ResizeObserver)new ResizeObserver(resize).observe(stage);else window.addEventListener('resize',resize);
  resize();
  try{const s=JSON.parse(sessionStorage.getItem('bht_cam3')||'null');
    if(s&&s.t){Object.assign(tgt,s.t);Object.assign(cur,s.t);auto=!!s.a;setActive(s.n||'');
      if(s.n&&PRE[s.n])tgt.r=rEff(s.n);}else go('overview',true);}catch(e){go('overview',true);}
  $('auto').classList.toggle('on',auto);

  const ptrs=new Map();let pinch0=0;
  const dist=()=>{const a=Array.from(ptrs.values());return Math.hypot(a[0].x-a[1].x,a[0].y-a[1].y);};
  canvas.addEventListener('pointerdown',e=>{try{canvas.setPointerCapture(e.pointerId);}catch(x){}
    ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY});dragging=true;if(ptrs.size===2)pinch0=dist();});
  canvas.addEventListener('pointermove',e=>{const p=ptrs.get(e.pointerId);if(!p)return;
    const dx=e.clientX-p.x,dy=e.clientY-p.y;p.x=e.clientX;p.y=e.clientY;
    if(ptrs.size===1){if(Math.abs(dx)+Math.abs(dy)>0)setActive('');tgt.th-=dx*0.007;tgt.ph=clamp(tgt.ph-dy*0.006,0.2,1.5);}
    else if(ptrs.size===2){const d=dist();if(pinch0>0){tgt.r=clamp(tgt.r*pinch0/d,5,70);setActive('');}pinch0=d;}});
  const endP=e=>{ptrs.delete(e.pointerId);if(ptrs.size<2)pinch0=0;if(!ptrs.size){dragging=false;save();}};
  canvas.addEventListener('pointerup',endP);canvas.addEventListener('pointercancel',endP);
  canvas.addEventListener('wheel',e=>{e.preventDefault();tgt.r=clamp(tgt.r*Math.exp(e.deltaY*0.0012),5,70);setActive('');save();},{passive:false});
  btns.forEach(b=>b.addEventListener('click',()=>go(b.dataset.v)));
  $('reset').addEventListener('click',()=>go('overview'));
  canvas.addEventListener('dblclick',()=>go('overview'));
  $('auto').addEventListener('click',()=>{auto=!auto;$('auto').classList.toggle('on',auto);save();});

  /* =====================================================
     F. ANIMATION LOOP
  ===================================================== */
  const S={soc:P.has_data?PV.soc:0,soh:P.has_data?PV.soh:0};
  const T={soc:P.has_data?O.soc:0,soh:P.has_data?O.soh:0};
  const tempC=P.has_data?Number(I.temperature_c):25;
  const curA=P.has_data?Math.abs(Number(I.current_a)):0;
  const flow=P.has_data?clamp(0.35+0.65*curA/P.max_current,0.35,1.1):0.12;
  const dirCell=P.state==='Charging'?-1:1,dirRail=P.state==='Charging'?1:-1;
  const tintBlue=new THREE.Color(0x6fb4ff),tintAmber=new THREE.Color(0xffc857);
  CP.mat.color.copy(P.state==='Charging'?tintBlue:tintAmber);RP.mat.color.copy(P.state==='Charging'?tintBlue:tintAmber);
  const col=new THREE.Color(),clock=new THREE.Clock(),tmpV=new THREE.Vector3();
  const KEYS=['tx','ty','tz','th','ph','r'];

  function frame(){
    requestAnimationFrame(frame);
    const dt=Math.min(clock.getDelta(),0.05),t=clock.elapsedTime;
    const k=1-Math.exp(-dt*2.5),gE=ease(clamp(t/1.4,0,1));

    S.soc+=(T.soc-S.soc)*k;S.soh+=(T.soh-S.soh)*k;
    const fr=S.soc/100,si=socInfo(S.soc),hi=sohInfo(S.soh);
    col.set(si.c);fillMat.color.copy(col);fillMat.emissive.copy(col);barMat.color.copy(col);barMat.emissive.copy(col);
    const flick=(S.soh<70&&P.has_data)?0.25*Math.sin(t*9):0;
    fillMat.emissiveIntensity=0.85+0.12*Math.sin(t*2)+flick;
    for(let i=0;i<fills.length;i++)fills[i].scale.y=Math.max(0.001,fr);
    bar.scale.x=Math.max(0.001,fr);
    core.color.copy(col);core.intensity=0.3+1.5*fr;
    shellMat.emissiveIntensity=tempC>=40?clamp((tempC-38)/22,0,0.5):0;
    col.set(hi.c);ringMat.color.copy(col);ringMat.emissive.copy(col);
    if(Math.abs(S.soh-lastArc)>0.15){lastArc=S.soh;ringArc.geometry.dispose();
      ringArc.geometry=new THREE.TorusGeometry(3.7,.06,12,160,Math.max(0.001,Math.PI*2*S.soh/100));}

    const Hh=2.3*Math.max(fr,0.02);CP.p.visible=fr>0.03;
    for(let i=0;i<CP.n;i++){ct[i]=(((ct[i]+dirCell*cs[i]*flow*dt)%1)+1)%1;
      CP.pos[i*3]=cx[i];CP.pos[i*3+1]=0.3+ct[i]*Hh;CP.pos[i*3+2]=cz[i];}
    CP.geo.attributes.position.needsUpdate=true;
    for(let i=0;i<RP.n;i++){rt[i]=(((rt[i]+dirRail*rs[i]*flow*dt)%1)+1)%1;
      RP.pos[i*3]=-2.84+rt[i]*5.68;RP.pos[i*3+1]=3.1+0.6*Math.sin(Math.PI*rt[i]);RP.pos[i*3+2]=rz[i];}
    RP.geo.attributes.position.needsUpdate=true;

    for(let i=0;i<gauges.length;i++)gauges[i].step(k);
    for(let i=0;i<grow.length;i++){const o=grow[i];o.m.scale.y=Math.max(.001,o.h*gE);
      if(o.tag)o.tag.position.y=o.base+o.h*gE+.3;}

    const kc=1-Math.exp(-dt*5);
    for(let i=0;i<KEYS.length;i++){const q=KEYS[i];cur[q]+=(tgt[q]-cur[q])*kc;}
    swayA+=((auto?0.28:0)-swayA)*(1-Math.exp(-dt*2));
    const th=cur.th+swayA*Math.sin(t*0.35),sp=Math.sin(cur.ph);
    camera.position.set(cur.tx+cur.r*sp*Math.sin(th),cur.ty+cur.r*Math.cos(cur.ph),cur.tz+cur.r*sp*Math.cos(th));
    camera.lookAt(cur.tx,cur.ty,cur.tz);

    const far=camera.position.length()>22;
    if(P.has_data)for(let i=0;i<L.length;i++){const o=L[i];tmpV.copy(o.v).project(camera);
      if(tmpV.z>1||far){o.el.style.opacity=0;continue;}o.el.style.opacity=1;
      o.el.style.left=((tmpV.x*.5+.5)*W)+'px';o.el.style.top=((-tmpV.y*.5+.5)*H_)+'px';}
    renderer.render(scene,camera);
  }
  frame();
  return true;
}

let ok=false;
try{ok=hasWebGL()&&!!window.THREE&&init3D();}catch(e){console.error(e);ok=false;}
if(!ok){$('nogl').style.display='flex';$('empty').style.display='none';}
})();
</script>
</body></html>
"""


def build_stage_payload(latest_record, prev_outputs, history):
    meta = {
        f: {
            "l": FEATURE_META[f][0], "u": FEATURE_META[f][1], "d": FEATURE_META[f][2],
            "lo": SENSOR_RANGES[f][0], "hi": SENSOR_RANGES[f][1],
        }
        for f in FEATURES
    }
    hist = [
        {
            "run": r["Run"], "time": r["Time"], "state": r["State"],
            **{f: r[f] for f in FEATURES},
            "soc": float(r["soc"]), "soh": float(r["soh"]), "rul": float(r["rul"]),
        }
        for r in history[-20:]
    ]
    base = {
        "features": FEATURES,
        "meta": meta,
        "max_current": SENSOR_RANGES["current_a"][1],
        "has_data": latest_record is not None,
        "outputs": None, "prev": None, "inputs": None, "state": "Standby",
        "rul_progress": 0, "timestamp": None, "status": {}, "soh_text": "",
        "history": hist,
    }
    if latest_record is None:
        return base
    out = latest_record["outputs"]
    reading = latest_record["reading"]
    total = reading["cycle_number"] + out["rul"]
    base.update({
        "outputs": {"soc": out["soc"], "soh": out["soh"], "rul": out["rul"]},
        "prev": (
            {"soc": prev_outputs["soc"], "soh": prev_outputs["soh"], "rul": prev_outputs["rul"]}
            if prev_outputs else None
        ),
        "inputs": reading,
        "state": latest_record["state"],
        "timestamp": latest_record["timestamp"],
        "status": {f: list(sensor_status(f, reading[f], reading)) for f in FEATURES},
        "soh_text": soh_info(out["soh"])[2],
        # Display-only visual: share of (cycles used + predicted RUL) still left.
        "rul_progress": (out["rul"] / total) if total > 0 else 0,
    })
    return base


st.markdown(
    '<div class="section-title">Interactive 3D Battery Digital Twin</div>'
    '<div class="section-sub">Everything below is 3D · drag to rotate · scroll or pinch to zoom · '
    'use the buttons at the bottom of the scene to fly between Battery, Sensors, Predictions and Analytics</div>',
    unsafe_allow_html=True,
)

if THREE_JS_PATH.exists():
    three_tag = "<script>" + THREE_JS_PATH.read_text(encoding="utf-8") + "</script>"
else:
    three_tag = '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>'

stage_html = (
    STAGE_HTML
    .replace("__THREE_TAG__", three_tag)
    .replace(
        "__PAYLOAD__",
        json.dumps(build_stage_payload(latest, st.session_state.prev_outputs, st.session_state.history)),
    )
)
components.html(stage_html, height=820, scrolling=False)

if not THREE_JS_PATH.exists():
    st.caption("Tip: save Three.js as static/three.min.js so the 3D world works fully offline.")

# After rendering once, make "previous" equal to "current" so later reruns do
# not replay the transition from the older prediction.
if latest is not None:
    st.session_state.prev_outputs = latest["outputs"]


# =========================================================
# 10. DETAILS AND DISCLAIMER
# =========================================================

if latest is not None:
    with st.expander("View complete model input and prediction details"):
        st.json({
            "input_features (Simulated Sensor Data)": latest["reading"],
            "operating_state": latest["state"],
            "model_predictions_displayed": {k: latest["outputs"][k] for k in ("soc", "soh", "rul")},
            "raw_model_outputs_before_display_clamping": {k: latest["outputs"][k + "_raw"] for k in ("soc", "soh", "rul")},
        })

st.caption(
    "All sensor values are randomly simulated and this app is not connected to any real sensors. "
    "SoC, SoH and RUL come from your saved models. If those models were trained on synthetic data, "
    "the results are illustrative and are not validated physical measurements."
)