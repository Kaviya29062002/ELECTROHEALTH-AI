from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse


class AttritionViewTests(TestCase):
    def test_deploy_attrition_returns_response_when_model_is_not_fitted(self):
        user = get_user_model().objects.create_user(username='tester', password='secret123')
        self.client.force_login(user)

        response = self.client.post(
            reverse('Deploy_Attrition'),
            {
                'age': 55,
                'business_travel': 'Travel_Rarely',
                'department': 'Sales',
                'education_field': 'Life Sciences',
                'gender': 'Male',
                'job_role': 'Sales Executive',
                'job_level': 3,
                'marital_status': 'Married',
                'monthly_income': 10239,
                'percent_salary_hike': 14,
                'stock_option_level': 1,
                'job_satisfaction': 4,
                'environment_satisfaction': 1,
                'job_involvement': 3,
                'work_life_balance': 3,
                'relationship_satisfaction': 4,
                'overtime': 'No',
                'years_at_company': 1,
                'years_in_current_role': 0,
                'years_since_last_promotion': 1,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Prediction')
