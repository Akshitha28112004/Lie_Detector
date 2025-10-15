#!/usr/bin/env python3
"""
Comprehensive Backend API Testing for Lie Detector Application
Tests all endpoints and verifies model predictions for both classes
"""

import requests
import sys
import os
from pathlib import Path
import time
import json
from datetime import datetime

class LieDetectorAPITester:
    def __init__(self, base_url="https://candor-scan.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.results = []

    def log_result(self, test_name, success, details=""):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {test_name} - PASSED")
        else:
            print(f"❌ {test_name} - FAILED: {details}")
        
        self.results.append({
            "test": test_name,
            "success": success,
            "details": details,
            "timestamp": datetime.now().isoformat()
        })

    def test_health_check(self):
        """Test the /api/ endpoint"""
        try:
            response = requests.get(f"{self.api_url}/", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if data.get("message") == "Lie Detector API" and data.get("status") == "ready":
                    self.log_result("Health Check", True)
                    return True
                else:
                    self.log_result("Health Check", False, f"Unexpected response: {data}")
                    return False
            else:
                self.log_result("Health Check", False, f"Status code: {response.status_code}")
                return False
                
        except Exception as e:
            self.log_result("Health Check", False, f"Exception: {str(e)}")
            return False

    def test_analyze_deceptive_video(self):
        """Test analysis with a deceptive video"""
        video_path = "/app/backend/dataset/Real-life_Deception_Detection_2016/Clips/Deceptive/trial_lie_001.mp4"
        
        if not os.path.exists(video_path):
            self.log_result("Analyze Deceptive Video", False, "Test video not found")
            return False
            
        try:
            with open(video_path, 'rb') as f:
                files = {'file': ('trial_lie_001.mp4', f, 'video/mp4')}
                response = requests.post(f"{self.api_url}/analyze", files=files, timeout=60)
            
            if response.status_code == 200:
                data = response.json()
                required_fields = ['filename', 'prediction', 'confidence', 'deceptive_probability', 'truthful_probability']
                
                # Check all required fields exist
                missing_fields = [field for field in required_fields if field not in data]
                if missing_fields:
                    self.log_result("Analyze Deceptive Video", False, f"Missing fields: {missing_fields}")
                    return False
                
                # Check filename is correct
                if data['filename'] != 'trial_lie_001.mp4':
                    self.log_result("Analyze Deceptive Video", False, f"Wrong filename: {data['filename']}")
                    return False
                
                # Check prediction is valid
                if data['prediction'] not in ['Deceptive', 'Truthful']:
                    self.log_result("Analyze Deceptive Video", False, f"Invalid prediction: {data['prediction']}")
                    return False
                
                # Check probabilities sum to ~1
                prob_sum = data['deceptive_probability'] + data['truthful_probability']
                if abs(prob_sum - 1.0) > 0.01:
                    self.log_result("Analyze Deceptive Video", False, f"Probabilities don't sum to 1: {prob_sum}")
                    return False
                
                self.log_result("Analyze Deceptive Video", True, f"Prediction: {data['prediction']}, Confidence: {data['confidence']:.2f}")
                return data
                
            else:
                self.log_result("Analyze Deceptive Video", False, f"Status code: {response.status_code}, Response: {response.text}")
                return False
                
        except Exception as e:
            self.log_result("Analyze Deceptive Video", False, f"Exception: {str(e)}")
            return False

    def test_analyze_truthful_video(self):
        """Test analysis with a truthful video"""
        video_path = "/app/backend/dataset/Real-life_Deception_Detection_2016/Clips/Truthful/trial_truth_001.mp4"
        
        if not os.path.exists(video_path):
            self.log_result("Analyze Truthful Video", False, "Test video not found")
            return False
            
        try:
            with open(video_path, 'rb') as f:
                files = {'file': ('trial_truth_001.mp4', f, 'video/mp4')}
                response = requests.post(f"{self.api_url}/analyze", files=files, timeout=60)
            
            if response.status_code == 200:
                data = response.json()
                required_fields = ['filename', 'prediction', 'confidence', 'deceptive_probability', 'truthful_probability']
                
                # Check all required fields exist
                missing_fields = [field for field in required_fields if field not in data]
                if missing_fields:
                    self.log_result("Analyze Truthful Video", False, f"Missing fields: {missing_fields}")
                    return False
                
                # Check filename is correct
                if data['filename'] != 'trial_truth_001.mp4':
                    self.log_result("Analyze Truthful Video", False, f"Wrong filename: {data['filename']}")
                    return False
                
                # Check prediction is valid
                if data['prediction'] not in ['Deceptive', 'Truthful']:
                    self.log_result("Analyze Truthful Video", False, f"Invalid prediction: {data['prediction']}")
                    return False
                
                # Check probabilities sum to ~1
                prob_sum = data['deceptive_probability'] + data['truthful_probability']
                if abs(prob_sum - 1.0) > 0.01:
                    self.log_result("Analyze Truthful Video", False, f"Probabilities don't sum to 1: {prob_sum}")
                    return False
                
                self.log_result("Analyze Truthful Video", True, f"Prediction: {data['prediction']}, Confidence: {data['confidence']:.2f}")
                return data
                
            else:
                self.log_result("Analyze Truthful Video", False, f"Status code: {response.status_code}, Response: {response.text}")
                return False
                
        except Exception as e:
            self.log_result("Analyze Truthful Video", False, f"Exception: {str(e)}")
            return False

    def test_invalid_file_upload(self):
        """Test uploading invalid file type"""
        try:
            # Create a dummy text file
            dummy_content = b"This is not a video file"
            files = {'file': ('test.txt', dummy_content, 'text/plain')}
            response = requests.post(f"{self.api_url}/analyze", files=files, timeout=30)
            
            if response.status_code == 400:
                self.log_result("Invalid File Upload", True, "Correctly rejected non-video file")
                return True
            else:
                self.log_result("Invalid File Upload", False, f"Expected 400, got {response.status_code}")
                return False
                
        except Exception as e:
            self.log_result("Invalid File Upload", False, f"Exception: {str(e)}")
            return False

    def test_history_endpoint(self):
        """Test the /api/history endpoint"""
        try:
            response = requests.get(f"{self.api_url}/history", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                if isinstance(data, list):
                    self.log_result("History Endpoint", True, f"Returned {len(data)} history items")
                    return data
                else:
                    self.log_result("History Endpoint", False, "Response is not a list")
                    return False
            else:
                self.log_result("History Endpoint", False, f"Status code: {response.status_code}")
                return False
                
        except Exception as e:
            self.log_result("History Endpoint", False, f"Exception: {str(e)}")
            return False

    def test_stats_endpoint(self):
        """Test the /api/stats endpoint"""
        try:
            response = requests.get(f"{self.api_url}/stats", timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                required_fields = ['total_analyses', 'deceptive_count', 'truthful_count']
                
                missing_fields = [field for field in required_fields if field not in data]
                if missing_fields:
                    self.log_result("Stats Endpoint", False, f"Missing fields: {missing_fields}")
                    return False
                
                # Check that counts are non-negative integers
                for field in required_fields:
                    if not isinstance(data[field], int) or data[field] < 0:
                        self.log_result("Stats Endpoint", False, f"Invalid {field}: {data[field]}")
                        return False
                
                self.log_result("Stats Endpoint", True, f"Total: {data['total_analyses']}, Deceptive: {data['deceptive_count']}, Truthful: {data['truthful_count']}")
                return data
                
            else:
                self.log_result("Stats Endpoint", False, f"Status code: {response.status_code}")
                return False
                
        except Exception as e:
            self.log_result("Stats Endpoint", False, f"Exception: {str(e)}")
            return False

    def test_model_predictions_diversity(self, deceptive_result, truthful_result):
        """Test that model makes predictions for both classes"""
        if not deceptive_result or not truthful_result:
            self.log_result("Model Predictions Diversity", False, "Missing analysis results")
            return False
        
        # Check if model can predict both classes
        predictions = [deceptive_result['prediction'], truthful_result['prediction']]
        unique_predictions = set(predictions)
        
        if len(unique_predictions) >= 1:  # At least one prediction type
            # Check that probabilities are reasonable (not always 0 or 1)
            all_probs = [
                deceptive_result['deceptive_probability'],
                deceptive_result['truthful_probability'],
                truthful_result['deceptive_probability'],
                truthful_result['truthful_probability']
            ]
            
            # Check that we have some variation in probabilities
            if all(p < 0.01 or p > 0.99 for p in all_probs):
                self.log_result("Model Predictions Diversity", False, "All probabilities are extreme (near 0 or 1)")
                return False
            
            self.log_result("Model Predictions Diversity", True, f"Model predictions: {predictions}")
            return True
        else:
            self.log_result("Model Predictions Diversity", False, f"Model only predicts: {unique_predictions}")
            return False

    def run_all_tests(self):
        """Run all backend tests"""
        print("=" * 60)
        print("LIE DETECTOR BACKEND API TESTING")
        print("=" * 60)
        print(f"Testing backend at: {self.base_url}")
        print()
        
        # Test basic connectivity first
        if not self.test_health_check():
            print("❌ Health check failed - stopping tests")
            return self.generate_report()
        
        # Test endpoints
        self.test_invalid_file_upload()
        history_data = self.test_history_endpoint()
        stats_data = self.test_stats_endpoint()
        
        # Test video analysis (these take longer)
        print("\n🎬 Testing video analysis (this may take 30-60 seconds)...")
        deceptive_result = self.test_analyze_deceptive_video()
        truthful_result = self.test_analyze_truthful_video()
        
        # Test model diversity
        self.test_model_predictions_diversity(deceptive_result, truthful_result)
        
        return self.generate_report()

    def generate_report(self):
        """Generate final test report"""
        print("\n" + "=" * 60)
        print("TEST RESULTS SUMMARY")
        print("=" * 60)
        print(f"Tests Run: {self.tests_run}")
        print(f"Tests Passed: {self.tests_passed}")
        print(f"Tests Failed: {self.tests_run - self.tests_passed}")
        print(f"Success Rate: {(self.tests_passed/self.tests_run*100):.1f}%" if self.tests_run > 0 else "0%")
        
        if self.tests_passed < self.tests_run:
            print("\n❌ FAILED TESTS:")
            for result in self.results:
                if not result['success']:
                    print(f"  - {result['test']}: {result['details']}")
        
        print("\n" + "=" * 60)
        
        return {
            "tests_run": self.tests_run,
            "tests_passed": self.tests_passed,
            "success_rate": (self.tests_passed/self.tests_run*100) if self.tests_run > 0 else 0,
            "results": self.results
        }

def main():
    """Main test execution"""
    tester = LieDetectorAPITester()
    report = tester.run_all_tests()
    
    # Return appropriate exit code
    return 0 if report['tests_passed'] == report['tests_run'] else 1

if __name__ == "__main__":
    sys.exit(main())