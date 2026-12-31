
import json
import random
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth import logout as auth_logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import (
    LoginView,
    PasswordResetView,
    PasswordChangeView,
)
from django.contrib.messages.views import SuccessMessageMixin
from django.urls import reverse_lazy
from django.views import View

from .forms import (
    RegisterForm,
    LoginForm,
    UpdateUserForm,
    UpdateProfileForm,
)


# =========================================================
# HOME AND AUTHENTICATION
# =========================================================

def home(request):
    return render(request, "users/home.html")


@login_required(login_url="users-register")
def index(request):
    return render(request, "app/index.html")


def logout_view(request):
    auth_logout(request)
    return redirect("/")


class RegisterView(View):
    form_class = RegisterForm
    template_name = "users/register.html"

    def dispatch(self, request, *args, **kwargs):
        if request.user.is_authenticated:
            return redirect("/")
        return super().dispatch(request, *args, **kwargs)

    def get(self, request, *args, **kwargs):
        return render(
            request,
            self.template_name,
            {"form": self.form_class()},
        )

    def post(self, request, *args, **kwargs):
        form = self.form_class(request.POST)

        if form.is_valid():
            form.save()
            messages.success(
                request,
                f"Account created for "
                f"{form.cleaned_data.get('username')}",
            )
            return redirect("login")

        return render(
            request,
            self.template_name,
            {"form": form},
        )


class CustomLoginView(LoginView):
    form_class = LoginForm

    def form_valid(self, form):
        if not form.cleaned_data.get("remember_me"):
            self.request.session.set_expiry(0)
            self.request.session.modified = True

        return super().form_valid(form)


class ResetPasswordView(PasswordResetView):
    pass


class ChangePasswordView(
    SuccessMessageMixin,
    PasswordChangeView,
):
    template_name = "users/change_password.html"
    success_message = "Successfully Changed Your Password"
    success_url = reverse_lazy("users-home")


@login_required
def profile(request):
    user_form = UpdateUserForm(
        request.POST or None,
        instance=request.user,
    )

    profile_form = UpdateProfileForm(
        request.POST or None,
        request.FILES or None,
        instance=request.user.profile,
    )

    if request.method == "POST":
        if user_form.is_valid() and profile_form.is_valid():
            user_form.save()
            profile_form.save()

            messages.success(
                request,
                "Your profile is updated successfully",
            )
            return redirect("users-profile")

    return render(
        request,
        "users/profile.html",
        {
            "user_form": user_form,
            "profile_form": profile_form,
        },
    )



# =========================================================
# ELECTROHEALTH AI - BATTERY DIGITAL TWIN
# Django views.py
# =========================================================

import json
import random
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.shortcuts import render


# =========================================================
# BATTERY MODEL CONFIGURATION
# =========================================================

# Primary location of your saved multi-output model
BATTERY_MODEL_PATH = Path(
   r"C:/Users/kaviya_v/Music/ELECTROHEALTH_AI/ELECTROHEALTH_AI/Deploy/users/electrohealth_battery_model.pkl"
)

# Fallback: model stored in the Django project root
PROJECT_MODEL_PATH = (
    Path(settings.BASE_DIR) / "users" / "electrohealth_battery_model.pkl"
)

BATTERY_FEATURES = [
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

BATTERY_TARGETS = [
    "soc_percent",
    "soh_percent",
    "rul_cycles",
]

# The model uses the same 10 features as the training notebook.
FEATURE_META = {
    "cycle_number": {
        "l": "Cycle Number",
        "u": "cycles",
        "d": 0,
        "lo": 0,
        "hi": 1500,
    },
    "ambient_temperature_c": {
        "l": "Ambient Temperature",
        "u": "°C",
        "d": 1,
        "lo": 15,
        "hi": 38,
    },
    "current_a": {
        "l": "Current",
        "u": "A",
        "d": 2,
        "lo": 0.5,
        "hi": 4,
    },
    "load_power_w": {
        "l": "Load Power",
        "u": "W",
        "d": 2,
        "lo": 1.5,
        "hi": 17,
    },
    "operation_time_min": {
        "l": "Operation Time",
        "u": "min",
        "d": 1,
        "lo": 5,
        "hi": 180,
    },
    "nominal_capacity_ah": {
        "l": "Nominal Capacity",
        "u": "Ah",
        "d": 2,
        "lo": 2,
        "hi": 3,
    },
    "voltage_v": {
        "l": "Voltage",
        "u": "V",
        "d": 3,
        "lo": 3,
        "hi": 4.2,
    },
    "temperature_c": {
        "l": "Cell Temperature",
        "u": "°C",
        "d": 1,
        "lo": 15,
        "hi": 55,
    },
    "internal_resistance_mohm": {
        "l": "Internal Resistance",
        "u": "mΩ",
        "d": 1,
        "lo": 20,
        "hi": 120,
    },
    "capacity_ah": {
        "l": "Battery Capacity",
        "u": "Ah",
        "d": 2,
        "lo": 1.2,
        "hi": 3,
    },
}


# =========================================================
# LOAD THE SINGLE SAVED MODEL
# =========================================================

_BATTERY_BUNDLE = None


def load_battery_model():
    """
    Load the saved model bundle containing:
        model
        features
        targets

    Cache it after the first successful load.
    """

    global _BATTERY_BUNDLE

    if _BATTERY_BUNDLE is not None:
        return _BATTERY_BUNDLE

    if BATTERY_MODEL_PATH.is_file():
        model_path = BATTERY_MODEL_PATH
    elif PROJECT_MODEL_PATH.is_file():
        model_path = PROJECT_MODEL_PATH
    else:
        raise FileNotFoundError(
            "Battery model file was not found. Checked:\n"
            f"1. {BATTERY_MODEL_PATH}\n"
            f"2. {PROJECT_MODEL_PATH}\n\n"
            "Copy electrohealth_battery_model.pkl to one of "
            "these locations."
        )

    bundle = joblib.load(model_path)

    required_keys = {"model", "features", "targets"}

    if not isinstance(bundle, dict):
        raise ValueError(
            "The saved file must contain a dictionary with "
            "'model', 'features', and 'targets'."
        )

    missing_keys = required_keys - set(bundle.keys())

    if missing_keys:
        raise ValueError(
            f"Saved model metadata is missing: {sorted(missing_keys)}"
        )

    saved_features = list(bundle["features"])
    saved_targets = list(bundle["targets"])

    if saved_features != BATTERY_FEATURES:
        raise ValueError(
            "Feature order mismatch.\n"
            f"Saved features: {saved_features}\n"
            f"Django features: {BATTERY_FEATURES}"
        )

    if saved_targets != BATTERY_TARGETS:
        raise ValueError(
            "Target order mismatch.\n"
            f"Saved targets: {saved_targets}\n"
            f"Django targets: {BATTERY_TARGETS}"
        )

    _BATTERY_BUNDLE = bundle

    return _BATTERY_BUNDLE


# =========================================================
# GENERATE SIMULATED BATTERY SENSOR READINGS
# =========================================================

def generate_sensor_reading():
    """
    Generate simulated readings for the digital twin.

    These are simulated values, not readings from physical
    battery sensors.
    """

    cycle = random.randint(10, 1200)

    nominal_capacity = round(
        random.uniform(2.0, 3.0), 2
    )

    voltage = round(
        random.uniform(3.25, 4.18), 3
    )

    current = round(
        random.uniform(0.5, 4.0), 2
    )

    temperature = round(
        random.uniform(22.0, 43.0), 1
    )

    ambient = round(
        random.uniform(18.0, 35.0), 1
    )

    operation_time = round(
        random.uniform(10.0, 150.0), 1
    )

    resistance = round(
        min(
            120.0,
            max(
                20.0,
                20.0
                + cycle * 0.045
                + random.uniform(0.0, 15.0),
            ),
        ),
        1,
    )

    # Approximate electrical power
    load_power = round(voltage * current, 2)

    capacity = round(
        nominal_capacity
        * max(0.6, 1.0 - cycle / 3000.0)
        + random.uniform(-0.05, 0.05),
        2,
    )

    capacity = max(1.2, min(3.0, capacity))

    return {
        "cycle_number": cycle,
        "ambient_temperature_c": ambient,
        "current_a": current,
        "load_power_w": load_power,
        "operation_time_min": operation_time,
        "nominal_capacity_ah": nominal_capacity,
        "voltage_v": voltage,
        "temperature_c": temperature,
        "internal_resistance_mohm": resistance,
        "capacity_ah": capacity,
    }


# =========================================================
# PREDICT SOC, SOH, AND RUL WITH ONE MODEL INTERFACE
# =========================================================

def predict_battery_health(sensor_values, bundle):
    """
    Predict all three outputs from the saved model bundle.

    The saved MultiOutputRegressor internally contains an
    estimator for each target, but exposes one predict() call.
    """

    model = bundle["model"]
    features = list(bundle["features"])
    targets = list(bundle["targets"])

    input_df = pd.DataFrame(
        [[sensor_values[feature] for feature in features]],
        columns=features,
    )

    # One prediction call returns [SOC, SOH, RUL].
    raw_predictions = model.predict(input_df)
    raw_predictions = np.asarray(raw_predictions)

    if raw_predictions.shape != (1, 3):
        raise ValueError(
            "Unexpected prediction shape: "
            f"{raw_predictions.shape}. Expected (1, 3)."
        )

    values = raw_predictions[0]

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "The model returned an invalid prediction."
        )

    prediction_values = dict(zip(targets, values))

    return {
        "soc": round(
            float(
                np.clip(
                    prediction_values["soc_percent"],
                    0,
                    100,
                )
            ),
            2,
        ),
        "soh": round(
            float(
                np.clip(
                    prediction_values["soh_percent"],
                    0,
                    100,
                )
            ),
            2,
        ),
        "rul": round(
            max(
                0.0,
                float(prediction_values["rul_cycles"]),
            ),
            2,
        ),
    }


# =========================================================
# BATTERY DIGITAL TWIN DJANGO VIEW
# =========================================================

@login_required
def battery_digital_twin(request):
    history = request.session.get("battery_history", [])

    context = {
        "error": None,
        "prediction": None,
        "battery_input": {},
        "payload_json": "{}",
    }

    action = (
        request.POST.get("action")
        if request.method == "POST"
        else None
    )

    # -----------------------------------------------------
    # CLEAR HISTORY
    # -----------------------------------------------------

    if action == "clear":
        history = []

        request.session["battery_history"] = []
        request.session.modified = True

    # -----------------------------------------------------
    # GENERATE SENSOR VALUES AND PREDICT
    # -----------------------------------------------------

    elif request.method == "POST" and action in (
        "predict",
        "get_sensor",
    ):
        try:
            # Generate a fresh simulated sensor reading.
            sensor_values = generate_sensor_reading()

            # Load the one saved model bundle.
            bundle = load_battery_model()

            # Predict SOC, SOH, and RUL.
            predictions = predict_battery_health(
                sensor_values,
                bundle,
            )

            timestamp = datetime.now().astimezone().isoformat(
                timespec="seconds"
            )

            run_number = max(
                [
                    int(item.get("run", 0))
                    for item in history
                ],
                default=0,
            ) + 1

            record = {
                "run": run_number,
                "time": timestamp,
                "timestamp": timestamp,
                "state": "Discharging",
                **sensor_values,
                **predictions,
            }

            # Keep the latest 20 records.
            history.append(record)
            history = history[-20:]

            request.session["battery_history"] = history
            request.session.modified = True

            context["battery_input"] = sensor_values
            context["prediction"] = predictions

        except Exception as exc:
            # Display the error in the template.
            context["error"] = str(exc)

    # -----------------------------------------------------
    # PREPARE DATA FOR THE DIGITAL TWIN FRONTEND
    # -----------------------------------------------------

    has_data = bool(history)
    latest = history[-1] if has_data else {}

    inputs = {
        feature: latest.get(feature, 0)
        for feature in BATTERY_FEATURES
    }

    outputs = {
        "soc": float(latest.get("soc", 0)),
        "soh": float(latest.get("soh", 0)),
        "rul": float(latest.get("rul", 0)),
    }

    previous = (
        history[-2] if len(history) > 1 else latest
    )

    previous_outputs = {
        "soc": float(previous.get("soc", 0)),
        "soh": float(previous.get("soh", 0)),
        "rul": float(previous.get("rul", 0)),
    }

    # -----------------------------------------------------
    # FEATURE STATUS INDICATORS
    # -----------------------------------------------------

    status = {}

    for feature, meta in FEATURE_META.items():
        value = float(inputs[feature])

        if not has_data:
            status[feature] = ["STANDBY", "#6f86a3"]

        elif not meta["lo"] <= value <= meta["hi"]:
            status[feature] = ["CHECK", "#ff5a4d"]

        else:
            status[feature] = ["ACTIVE", "#4fd1a5"]

    # -----------------------------------------------------
    # FRONTEND PAYLOAD
    # -----------------------------------------------------

    payload = {
        "has_data": has_data,
        "features": BATTERY_FEATURES,
        "meta": FEATURE_META,
        "inputs": inputs,
        "outputs": outputs,
        "prev": previous_outputs,
        "history": history,
        "status": status,
        "timestamp": latest.get("timestamp", ""),
        "max_current": 4,
        "state": latest.get("state", "Standby"),
        "rul_progress": min(
            1.0,
            max(0.0, outputs["rul"] / 1500.0),
        ),
        "soh_text": (
            "Excellent"
            if outputs["soh"] >= 90
            else "Good"
            if outputs["soh"] >= 80
            else "Fair"
            if outputs["soh"] >= 70
            else "Degraded"
            if outputs["soh"] >= 60
            else "Critical"
        ),
    }

    context["payload_json"] = json.dumps(payload)

    if has_data:
        context["latest"] = {
            "timestamp": latest.get("timestamp", ""),
        }

    # -----------------------------------------------------
    # RENDER TEMPLATE
    # -----------------------------------------------------

    return render(
        request,
        "users/battery_digital_twin.html",
        context,
    )




from django.contrib.auth.decorators import login_required
from django.shortcuts import render, redirect
from django.utils import timezone
import numpy as np


@login_required
def battery_manual_input(request):
    error = None
    input_values = {}

    # Process manually submitted battery values
    if request.method == "POST":
        try:
            sensor_values = {}

            for feature in BATTERY_FEATURES:
                raw_value = request.POST.get(feature, "").strip()

                if not raw_value:
                    raise ValueError(
                        f"Please enter a value for "
                        f"{FEATURE_META[feature]['l']}."
                    )

                try:
                    value = float(raw_value)
                except ValueError:
                    raise ValueError(
                        f"{FEATURE_META[feature]['l']} must be a number."
                    )

                if not np.isfinite(value):
                    raise ValueError("Please enter finite numeric values.")

                meta = FEATURE_META[feature]

                if not meta["lo"] <= value <= meta["hi"]:
                    raise ValueError(
                        f"{meta['l']} must be between "
                        f"{meta['lo']} and {meta['hi']} {meta['u']}."
                    )

                sensor_values[feature] = value

            # Load the existing model and make predictions
            bundle = load_battery_model()
            predictions = predict_battery_health(
                sensor_values,
                bundle
            )

            # Save the prediction to session history
            history = request.session.get("battery_history", [])

            run_number = max(
                [int(item.get("run", 0)) for item in history],
                default=0
            ) + 1

            timestamp = timezone.localtime().isoformat(
                timespec="seconds"
            )

            record = {
                "run": run_number,
                "time": timestamp,
                "timestamp": timestamp,
                "state": "Manual Input",
                **sensor_values,
                **predictions,
            }

            history.append(record)
            request.session["battery_history"] = history[-20:]
            request.session.modified = True

            # Redirect to your existing 3D digital twin
            return redirect("battery_digital_twin")

        except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
            error = str(exc)

        except Exception:
            error = (
                "Prediction failed. Check the model file and "
                "Django terminal for the error."
            )

        # Preserve entered values if validation or prediction fails
        input_values = {
            feature: request.POST.get(feature, "")
            for feature in BATTERY_FEATURES
        }

    # Always construct the form fields, including for GET requests
    form_fields = []

    for feature in BATTERY_FEATURES:
        meta = FEATURE_META[feature]

        form_fields.append({
            "name": feature,
            "label": meta["l"],
            "unit": meta["u"],
            "minimum": meta["lo"],
            "maximum": meta["hi"],
            "value": input_values.get(feature, ""),
        })

    context = {
        "form_fields": form_fields,
        "error": error,
    }

    return render(
        request,
        "users/battery_manual_input.html",
        context
    )

