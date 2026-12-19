import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from features import extract_features
from predictor import predict_url, validate_url
import database


class TestURLFeatures(unittest.TestCase):

    def test_ip_address_detection(self):
        result = extract_features("http://192.0.2.10/login")

        self.assertEqual(result["has_ip_address"], 1)
        self.assertEqual(result["has_https"], 0)

    def test_suspicious_keyword_detection(self):
        result = extract_features(
            "http://example.com/account/verify"
        )

        self.assertEqual(result["has_suspicious_keyword"], 1)

    def test_https_detection(self):
        result = extract_features("https://www.example.com")

        self.assertEqual(result["has_https"], 1)

    def test_feature_count(self):
        result = extract_features("https://www.example.com")

        self.assertEqual(len(result), 23)


class TestURLValidation(unittest.TestCase):

    def test_empty_url_rejected(self):
        with self.assertRaises(ValueError):
            validate_url("")

    def test_none_rejected(self):
        with self.assertRaises(ValueError):
            validate_url(None)

    def test_oversized_url_rejected(self):
        with self.assertRaises(ValueError):
            validate_url("a" * 2049)

    def test_control_characters_rejected(self):
        with self.assertRaises(ValueError):
            validate_url("https://example.com\nmalicious")


class TestModelPrediction(unittest.TestCase):

    def test_prediction_output(self):
        model_file = Path("models/phishguard_model.joblib")

        if not model_file.is_file():
            self.skipTest("Train the model before running this test.")

        result = predict_url("https://www.example.com")

        self.assertIn(result["prediction"], ["Phishing", "Legitimate"])

        self.assertGreaterEqual(
            result["phishing_probability"], 0
        )

        self.assertLessEqual(
            result["phishing_probability"], 100
        )

        self.assertAlmostEqual(
            result["phishing_probability"]
            + result["legitimate_probability"],
            100,
            places=1
        )

        self.assertIn("risk_indicators", result)
        self.assertIn("warning", result)


class TestDatabase(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"

        self.db_patch = patch.object(
            database, "DB_PATH", self.db_path
        )
        self.db_patch.start()

        database.initialize_database()

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_database_initialization(self):
        self.assertTrue(self.db_path.exists())

    def test_save_and_retrieve_scan(self):
        test_result = {
            "url": "https://www.example.com",
            "prediction": "Legitimate",
            "phishing_probability": 2.5,
            "legitimate_probability": 97.5
        }

        database.save_scan(test_result)

        records = database.get_scans()

        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0]["url"],
            test_result["url"]
        )
        self.assertEqual(
            records[0]["prediction"],
            "Legitimate"
        )

    def test_multiple_scans_are_stored(self):
        for number in range(3):
            database.save_scan({
                "url": f"https://example{number}.com",
                "prediction": "Legitimate",
                "phishing_probability": 10.0,
                "legitimate_probability": 90.0
            })

        self.assertEqual(len(database.get_scans()), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
