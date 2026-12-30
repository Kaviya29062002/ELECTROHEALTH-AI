from django.db import models
from django.contrib.auth.models import User
from PIL import Image


# Extending User Model Using a One-To-One Link
class Profile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE)

    avatar = models.ImageField(default='default.jpg', upload_to='profile_images')
    bio = models.TextField()

    def __str__(self):
        return self.user.username

    # resizing images
    def save(self, *args, **kwargs):
        super().save()

        img = Image.open(self.avatar.path)

        if img.height > 100 or img.width > 100:
            new_img = (100, 100)
            img.thumbnail(new_img)
            img.save(self.avatar.path)
            
from django.db import models
from django.contrib.auth.models import User

class VaricossData(models.Model):

    user = models.ForeignKey(User, on_delete=models.CASCADE)

    age = models.IntegerField()
    gender = models.CharField(max_length=100)
    BMI = models.FloatField()
    family_history = models.CharField(max_length=100)
    occupation_type = models.CharField(max_length=100)
    duration_standing_hours = models.FloatField()
    pregnancy_history = models.FloatField()
    blood_pressure = models.FloatField()
    smoking_status = models.CharField(max_length=100)
    swelling = models.CharField(max_length=100)
    skin_discoloration = models.CharField(max_length=100)
    physical_activity = models.CharField(max_length=100)
    leg_pain_level = models.CharField(max_length=100)

    label = models.CharField(max_length=200)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - {self.label}"
    



from django.db import models
from django.contrib.auth.models import User


class EmployeeAttrition(models.Model):

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE
    )

    age = models.IntegerField()

    business_travel = models.CharField(
        max_length=100
    )

    department = models.CharField(
        max_length=100
    )

    education_field = models.CharField(
        max_length=100
    )

    gender = models.CharField(
        max_length=100
    )

    job_role = models.CharField(
        max_length=100
    )

    job_level = models.IntegerField()

    marital_status = models.CharField(
        max_length=100
    )

    monthly_income = models.IntegerField()

    percent_salary_hike = models.IntegerField()

    stock_option_level = models.IntegerField()

    job_satisfaction = models.IntegerField()

    environment_satisfaction = models.IntegerField()

    job_involvement = models.IntegerField()

    work_life_balance = models.IntegerField()

    relationship_satisfaction = models.IntegerField()

    overtime = models.CharField(
        max_length=100
    )

    years_at_company = models.IntegerField()

    years_in_current_role = models.IntegerField()

    years_since_last_promotion = models.IntegerField()


    # Prediction result
    prediction = models.CharField(
        max_length=50
    )

    risk_probability = models.FloatField()


    created_at = models.DateTimeField(
        auto_now_add=True
    )


    def __str__(self):
        return f"{self.user.username} - {self.prediction}"    