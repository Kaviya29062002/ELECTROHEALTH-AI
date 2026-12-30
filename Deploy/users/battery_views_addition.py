# ---- ELECTROHEALTH AI Battery Digital Twin: append to users/views.py ----
# Keep your existing views. This is an additional view and helper set only.
import json as _battery_json
import math as _battery_math
from datetime import datetime as _battery_datetime
from pathlib import Path as _BatteryPath
import joblib as _battery_joblib
import numpy as _battery_np
import pandas as _battery_pd
from django.conf import settings as _battery_settings
from django.shortcuts import render as _battery_render

_BATTERY_FEATURES = ["cycle_number", "ambient_temperature_c", "current_a", "load_power_w", "operation_time_min", "nominal_capacity_ah", "voltage_v", "temperature_c", "internal_resistance_mohm", "capacity_ah"]
_BATTERY_META = {
 "cycle_number": ("Cycle number", "cycles", 0, "🔁"), "ambient_temperature_c": ("Ambient temp", "°C", 1, "🌤️"),
 "current_a": ("Current", "A", 2, "🔌"), "load_power_w": ("Load power", "W", 2, "💡"),
 "operation_time_min": ("Operation time", "min", 0, "⏱️"), "nominal_capacity_ah": ("Nominal capacity", "Ah", 2, "🔋"),
 "voltage_v": ("Voltage", "V", 3, "⚡"), "temperature_c": ("Battery temp", "°C", 1, "🌡️"),
 "internal_resistance_mohm": ("Int. resistance", "mΩ", 1, "🧲"), "capacity_ah": ("Present capacity", "Ah", 3, "📦")}
_BATTERY_RANGES = {"cycle_number":(0,1500),"ambient_temperature_c":(15.,38.),"current_a":(.5,4.),"load_power_w":(1.5,17.),"operation_time_min":(5,180),"nominal_capacity_ah":(2.,3.),"voltage_v":(3.,4.2),"temperature_c":(15.,55.),"internal_resistance_mohm":(20.,120.),"capacity_ah":(1.2,3.)}
_BATTERY_MAX_HISTORY = 50


def _battery_models():
    """Models live in users/; accepts either users/*.pkl or users/trained_models/*.pkl."""
    app_dir = _BatteryPath(__file__).resolve().parent
    candidates = [app_dir, app_dir / "trained_models"]
    loaded = []
    for filename in ("soc_model.pkl", "soh_model.pkl", "rul_model.pkl"):
        found = next((folder / filename for folder in candidates if (folder / filename).is_file()), None)
        if found is None:
            raise FileNotFoundError(f"Could not find {filename} inside {app_dir} or {app_dir / 'trained_models'}.")
        loaded.append(_battery_joblib.load(found))
    return loaded


def _battery_generate_reading():
    rng = _battery_np.random.default_rng()
    R = _BATTERY_RANGES
    def uni(key): return float(rng.uniform(*R[key]))
    cycle = int(rng.integers(0, 1501)); life = cycle / 1500
    nominal = round(uni("nominal_capacity_ah"), 2)
    capacity = min(nominal, nominal * (1 - .25 * life**1.1 * float(rng.uniform(.7,1.3))) + float(rng.normal(0,.01*nominal)))
    resistance = R["internal_resistance_mohm"][0] + 100 * (.15 + .55*life) * float(rng.uniform(.85,1.15)) + float(rng.normal(0,1.5))
    ambient = uni("ambient_temperature_c"); op_time = uni("operation_time_min"); current = uni("current_a")
    ohmic_drop = current * resistance / 1000; ocv = 3 + 1.2*float(rng.uniform(.08,.95))
    voltage = float(_battery_np.clip(ocv-ohmic_drop,*R["voltage_v"]))
    temperature = ambient + 5*current*ohmic_drop + float(rng.uniform(0,3))
    power = voltage*current*float(rng.uniform(.97,1.03))
    values = {"cycle_number":cycle,"ambient_temperature_c":ambient,"current_a":current,"load_power_w":power,"operation_time_min":op_time,"nominal_capacity_ah":nominal,"voltage_v":voltage,"temperature_c":temperature,"internal_resistance_mohm":resistance,"capacity_ah":capacity}
    for k in _BATTERY_FEATURES:
        lo,hi=R[k]; values[k]=int(values[k]) if k=="cycle_number" else round(float(_battery_np.clip(values[k],lo,hi)),_BATTERY_META[k][2]+1)
    return values, "Discharging"


def _battery_predict(reading, models):
    X = _battery_pd.DataFrame([{k: float(reading[k]) for k in _BATTERY_FEATURES}], columns=_BATTERY_FEATURES)
    outputs = {}
    for key, model in zip(("soc","soh","rul"), models):
        names = getattr(model, "feature_names_in_", None)
        Xi = X[list(names)] if names is not None and set(names) == set(_BATTERY_FEATURES) else X
        if names is not None and set(names) != set(_BATTERY_FEATURES):
            raise ValueError(f"{key.upper()} model feature names do not match the 10 dashboard inputs: {list(names)}")
        raw = float(_battery_np.asarray(model.predict(Xi)).reshape(-1)[0])
        if not _battery_math.isfinite(raw): raise ValueError(f"{key.upper()} model returned a non-finite value")
        outputs[key] = float(_battery_np.clip(raw,0,100)) if key in ("soc","soh") else max(0.,raw)
        outputs[key+"_raw"] = raw
    return outputs


def _battery_soh_info(v):
    if v >= 90: return "Excellent", "#4fd1a5", "Close to original condition with very little ageing."
    if v >= 80: return "Good", "#9bd86a", "Minor capacity fade; healthy for normal use."
    if v >= 70: return "Fair", "#ffc857", "Noticeable ageing; keep monitoring the trend."
    if v >= 60: return "Degraded", "#ff9f43", "Significant ageing; plan for replacement."
    return "Critical", "#ff5a4d", "Severe degradation; replacement recommended."


def _battery_sensor_status(feature, value, reading):
    lo,hi=_BATTERY_RANGES[feature]; frac=(abs(value)-lo)/(hi-lo) if hi>lo else .5
    if feature=="temperature_c": return ("HIGH","#ff6b5e") if value>=40 else (("WARM","#ffc857") if value>=32 else ("NORMAL","#4fd1a5"))
    if feature=="internal_resistance_mohm": return ("ELEVATED","#ff6b5e") if frac>.75 else (("RISING","#ffc857") if frac>.5 else ("NORMAL","#4fd1a5"))
    if feature=="voltage_v" and frac<.12: return "LOW","#ffc857"
    if feature=="current_a": return ("HEAVY LOAD","#ffc857") if frac>.85 else (("CHARGING" if value<0 else "DISCHARGE"),"#4fd1a5")
    if feature=="capacity_ah":
        ratio=value/max(reading["nominal_capacity_ah"],1e-6)
        return ("FADED","#ff6b5e") if ratio<.8 else (("AGEING","#ffc857") if ratio<.9 else ("HEALTHY","#4fd1a5"))
    if feature=="cycle_number" and frac>.8: return "HIGH WEAR","#ffc857"
    return "NOMINAL","#4fd1a5"


def _battery_stage_payload(latest, previous, history):
    meta={f:{"l":_BATTERY_META[f][0],"u":_BATTERY_META[f][1],"d":_BATTERY_META[f][2],"lo":_BATTERY_RANGES[f][0],"hi":_BATTERY_RANGES[f][1]} for f in _BATTERY_FEATURES}
    hist=[{"run":r["run"],"time":r["timestamp"],"state":r["state"],**r["reading"],"soc":r["outputs"]["soc"],"soh":r["outputs"]["soh"],"rul":r["outputs"]["rul"]} for r in history[-20:]]
    payload={"features":_BATTERY_FEATURES,"meta":meta,"max_current":4,"has_data":bool(latest),"outputs":None,"prev":None,"inputs":None,"state":"Standby","rul_progress":0,"timestamp":None,"status":{},"soh_text":"","history":hist}
    if latest:
        o=latest["outputs"]; reading=latest["reading"]; total=reading["cycle_number"]+o["rul"]
        payload.update({"outputs":{"soc":o["soc"],"soh":o["soh"],"rul":o["rul"]},"prev":previous or {"soc":o["soc"],"soh":o["soh"],"rul":o["rul"]},"inputs":reading,"state":latest["state"],"timestamp":latest["timestamp"],"status":{f:list(_battery_sensor_status(f,reading[f],reading)) for f in _BATTERY_FEATURES},"soh_text":_battery_soh_info(o["soh"])[2],"rul_progress":o["rul"]/total if total>0 else 0})
    return payload


def battery_digital_twin(request):
    """Standalone Django page for the original Three.js 3D battery dashboard."""
    state=request.session.get("battery_twin_state", {"latest":None,"previous":None,"history":[],"run_counter":0})
    error=None
    if request.method=="POST":
        action=request.POST.get("action")
        if action=="clear":
            state={"latest":None,"previous":None,"history":[],"run_counter":0}
        elif action=="predict":
            try:
                reading, operating_state=_battery_generate_reading()
                outputs=_battery_predict(reading,_battery_models())
                old=state.get("latest")
                state["previous"] = old["outputs"] if old else None
                state["run_counter"] = int(state.get("run_counter",0))+1
                latest={"reading":reading,"state":operating_state,"outputs":outputs,"timestamp":_battery_datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"run":state["run_counter"]}
                state["latest"]=latest
                state.setdefault("history",[]).append({"run":latest["run"],"timestamp":latest["timestamp"],"state":operating_state,"reading":reading,"outputs":{"soc":outputs["soc"],"soh":outputs["soh"],"rul":outputs["rul"]}})
                state["history"]=state["history"][-_BATTERY_MAX_HISTORY:]
            except Exception as exc:
                error=str(exc)
        request.session["battery_twin_state"]=state
    latest=state.get("latest")
    payload=_battery_stage_payload(latest,state.get("previous"),state.get("history",[]))
    context={"latest":latest,"error":error,"payload_json":_battery_json.dumps(payload,allow_nan=False),"details_json":_battery_json.dumps({"inputs":latest["reading"],"state":latest["state"],"predictions":latest["outputs"]},indent=2) if latest else ""}
    return _battery_render(request,"users/battery_digital_twin.html",context)
