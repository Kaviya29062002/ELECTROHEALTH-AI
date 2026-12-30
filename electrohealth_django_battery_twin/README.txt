ELECTROHEALTH AI — Django 3D Battery Digital Twin integration

FILES
1. battery_digital_twin.html — standalone page containing the original Three.js scene extracted from your uploaded app(1).py.
2. battery_views_addition.py — append this code to the END of users/views.py. Do not overwrite existing views.py.
3. urls_addition.txt — add the route line inside the existing urlpatterns list in users/urls.py.

INSTALL
- Put battery_digital_twin.html at: users/templates/users/battery_digital_twin.html
- Append battery_views_addition.py to users/views.py (avoid duplicate imports only if you prefer; imports here are aliased to avoid collisions).
- Add route line from urls_addition.txt to existing users/urls.py. Ensure `from . import views` exists.
- Model files are expected in either users/soc_model.pkl, users/soh_model.pkl, users/rul_model.pkl OR users/trained_models/ with those same names.
- Three.js: no local three.min.js file is required. The template loads Three.js r128 from cdnjs. Internet access is required when opening the page. If your deployment has no internet, download Three.js r128 separately and host it locally.
- Check base template route links use `{% url 'battery_digital_twin' %}` exactly, not a hyphenated name.
- Run: python manage.py check; python manage.py runserver; open /battery-digital-twin/

NOTE
The page uses the same ten input features and calls your existing saved models. Sensor values are simulated as in app(1).py; it is not connected to hardware. Keep the original project and other views unchanged.
