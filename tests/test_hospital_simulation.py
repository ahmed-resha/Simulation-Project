import unittest
from hospital_simulation import HospitalConfig, simulate_hospital, compare_hospital_configs

class HospitalTests(unittest.TestCase):
    def test_seed_reproducibility(self):
        a=simulate_hospital(HospitalConfig(seed=11))
        b=simulate_hospital(HospitalConfig(seed=11))
        self.assertEqual(a[2],b[2])
        self.assertTrue(a[0].equals(b[0]))
        self.assertTrue(a[1].equals(b[1]))

    def test_patient_accounting_and_utilization(self):
        _,_,s=simulate_hospital(HospitalConfig(hours=24,seed=5))
        self.assertEqual(s["Patients arrived"],s["Patients discharged"]+s["Patients remaining"])
        self.assertLessEqual(s["Doctor utilization (%)"],100)
        self.assertLessEqual(s["Nurse utilization (%)"],100)

    def test_comparison_has_two_rows(self):
        result=compare_hospital_configs(HospitalConfig(),HospitalConfig(doctors=4,nurses=5),3)
        self.assertEqual(len(result),2)
        self.assertIn("Mean Patients discharged",result.columns)

    def test_invalid_triage_probabilities(self):
        with self.assertRaises(ValueError):
            simulate_hospital(HospitalConfig(critical_probability=.8,urgent_probability=.4))

    def test_custom_distribution_validation(self):
        with self.assertRaises(ValueError):
            simulate_hospital(HospitalConfig(arrival_distribution="Custom",arrival_values=(3,5),arrival_probabilities=(0,0)))

if __name__=="__main__":
    unittest.main()
