from django.urls import path
from .views import home,index, profile, RegisterView,logout_view
from . import views
from .views import battery_digital_twin
urlpatterns = [
    path('', home, name='users-home'),
    path('register/', RegisterView.as_view(), name='users-register'),
    path('profile/', profile, name='users-profile'),
    path('logout_view/',logout_view,name='logout_view'),
    path('index/', index, name='users-index'),
    # path('Deploy_8/',views.Deploy_8,name='Deploy_8'),
    # path('Database',views.Database,name='Database'),
    # path('bott',views.bott,name='bott'),
    # path('chatbot/', views.chatbot_response_view,name='chatbot'),
    # path('Deploy_Attrition/', views.Deploy_Attrition,name='Deploy_Attrition'),
     path(
    "battery-digital-twin/",
    views.battery_digital_twin,
    name="battery_digital_twin",
),
path(
        "battery/manual/",
        views.battery_manual_input,
        name="battery_manual_input",
    ),
    ]


 