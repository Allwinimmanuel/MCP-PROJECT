"""
================================================================================
🚀 E-COMMERCE REAL-TIME DATA GENERATOR (MySQL + ML)
================================================================================

🎯 BUSINESS PROBLEMS SOLVED:
    ┌──────────────────────────────────────────────────────────────────────────┐
    │ PROBLEM 1: Discount Problem                                              │
    │ ► Solution: Calculate Max_Safe_Discount based on cost/MRP ratio          │
    │ ► Algorithm: Rule-based calculation with 5% safety margin                │
    │                                                                          │
    │ PROBLEM 2: Loss-Making Product Problem                                   │
    │ ► Solution: Track Profit/Loss for each transaction                       │
    │ ► Algorithm: Revenue - Total_Cost = Profit (negative = Loss)             │
    │                                                                          │
    │ PROBLEM 3: Risky Discount Problem                                        │
    │ ► Solution: ML Classification (Random Forest) predicts risky discounts   │
    │ ► Algorithm: Random Forest Classifier                                    │
    │ ► Why RF: Handles mixed data types, no overfitting, feature importance   │
    │                                                                          │
    │ PROBLEM 4: Wrong Pricing Problem                                         │
    │ ► Solution: ML Regression predicts expected profit                       │
    │ ► Algorithm: Random Forest Regressor                                     │
    │ ► Why RF: Accurate numerical predictions, robust to outliers             │
    │                                                                          │
    │ PROBLEM 5: Category Performance Unclear                                  │
    │ ► Solution: Real-time category-wise aggregation in MySQL views           │
    │ ► Technology: MySQL Views with GROUP BY                                  │
    │                                                                          │
    │ PROBLEM 6: Late Detection Problem                                        │
    │ ► Solution: Real-time ML predictions BEFORE transaction completes        │
    │ ► Technology: Inline ML prediction on each new row                       │
    │ ► Benefit: Catch risky discounts BEFORE they cause loss                  │
    └──────────────────────────────────────────────────────────────────────────┘

📊 WORKFLOW:
    ┌───────────────────────────────────────────────────────────────┐
    │  YOUR LAPTOP (VS Code Running)                                 │
    │                                                                │
    │  auto_realtime_mysql.py                                        │
    │  ├── Every 60 seconds...                                       │
    │  ├── Generates 10 NEW realistic rows                          │
    │  ├── Calculates: Profit, Risk, Discount Safety                │
    │  ├── Runs ML prediction on each row                           │
    │  └── Saves to → MySQL Database                                │
    │                                                                │
    │  MySQL (ecommerce_analytics) ←── Power BI connects LIVE here  │
    └───────────────────────────────────────────────────────────────┘
                           ↕ Live Connection
    ┌───────────────────────────────────────────────────────────────┐
    │  POWER BI DESKTOP                                              │
    │  ├── Refreshes every 1 minute automatically                   │
    │  ├── Dashboard shows NEW rows appearing live                  │
    │  └── All 6 dashboards update in real time                     │
    └───────────────────────────────────────────────────────────────┘

🔧 TECHNOLOGIES USED:
    - Python 3.x (Data generation, ML predictions)
    - MySQL (Real-time database storage)
    - Scikit-learn (Random Forest for classification & regression)
    - Power BI (Real-time dashboard visualization)

📅 DATE: 2026

HOW TO RUN:
    # First time: Create database with initial data
    py scripts/auto_realtime_mysql.py --init 1000

    # Then: Start continuous generation
    py scripts/auto_realtime_mysql.py

================================================================================
"""

import pandas as pd
import numpy as np
import random
import mysql.connector
from mysql.connector import Error
from datetime import datetime, timedelta
import time
import os
import joblib
import sys
import warnings

# Suppress all warnings
warnings.filterwarnings('ignore')

# ================================================================================
# CONFIGURATION
# ================================================================================
ROWS_PER_BATCH = 10          # Generate 10 new rows per cycle
INTERVAL_SECONDS = 25        # Run every 25 seconds
MODELS_PATH = "d:/MCP_PROJECT/ECommerce_Analytics/models"

# MySQL Database Configuration
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'password',  # Change to your MySQL password
    'database': 'ecommerce_analytics'
}

# ================================================================================
# BUSINESS PROBLEM SOLUTIONS - ALGORITHMS EXPLAINED
# ================================================================================
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                        ALGORITHM EXPLANATIONS                                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  1. RANDOM FOREST CLASSIFIER (for Risky Discount Prediction)                ║
║     ─────────────────────────────────────────────────────────                ║
║     WHY THIS ALGORITHM?                                                      ║
║     • Works with mixed data (numbers + categories)                          ║
║     • Ensemble method - combines 100 decision trees                         ║
║     • No overfitting - averages multiple trees                              ║
║     • Feature importance - tells us what affects risk most                  ║
║     • Handles imbalanced data (few risky vs many safe)                      ║
║                                                                              ║
║     HOW IT WORKS:                                                            ║
║     • Builds 100 decision trees on random subsets of data                   ║
║     • Each tree votes: "Risky" or "Safe"                                    ║
║     • Final prediction = majority vote                                       ║
║     • Confidence = % of trees agreeing                                       ║
║                                                                              ║
║  2. RANDOM FOREST REGRESSOR (for Profit Prediction)                         ║
║     ─────────────────────────────────────────────────────                    ║
║     WHY THIS ALGORITHM?                                                      ║
║     • Accurate for numerical predictions                                     ║
║     • Robust to outliers (extreme values don't affect much)                 ║
║     • Captures non-linear relationships                                      ║
║     • No need for feature scaling                                            ║
║                                                                              ║
║     HOW IT WORKS:                                                            ║
║     • Each tree predicts a profit value                                      ║
║     • Final prediction = average of all tree predictions                    ║
║     • Compare with actual profit to measure accuracy                        ║
║                                                                              ║
║  3. RULE-BASED DISCOUNT SAFETY (for Max Safe Discount)                      ║
║     ─────────────────────────────────────────────────────                    ║
║     FORMULA:                                                                 ║
║     Max_Safe_Discount = 100 - (Cost_Price/MRP × 100) - 5% margin            ║
║                                                                              ║
║     EXAMPLE:                                                                 ║
║     If Cost = ₹400, MRP = ₹1000                                             ║
║     Cost% = 40%, Max_Safe_Discount = 100 - 40 - 5 = 55%                     ║
║     Any discount > 55% will cause LOSS                                      ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ================================================================================
# WEIGHTED DISTRIBUTIONS (Realistic Indian E-Commerce)
# ================================================================================

CATEGORIES = {
    "Electronics": 0.25,
    "Fashion": 0.30,
    "Home & Kitchen": 0.15,
    "Beauty & Health": 0.12,
    "Books & Stationery": 0.08,
    "Sports & Outdoors": 0.10
}

PRODUCTS = {
    "Electronics": [
        ("Smartphone Pro Max", "TechBrand", 35000, 55000),
        ("Wireless Earbuds", "AudioMax", 1500, 3500),
        ("Smart Watch Series X", "TechBrand", 8000, 15000),
        ("Laptop Ultra", "ComputeX", 45000, 75000),
        ("Bluetooth Speaker", "AudioMax", 2000, 4500),
        ("Tablet Pro", "TechBrand", 25000, 40000),
        ("Gaming Console", "GameX", 30000, 50000),
        ("Power Bank 20000mAh", "PowerUp", 800, 2000),
        ("USB-C Hub", "TechGear", 1200, 2500),
        ("Wireless Mouse", "ComputeX", 500, 1200),
    ],
    "Fashion": [
        ("Men's Formal Shirt", "StyleCo", 400, 1200),
        ("Women's Kurta Set", "EthnicWear", 600, 1800),
        ("Denim Jeans Premium", "DenimX", 700, 1500),
        ("Running Shoes", "SportyFeet", 1200, 3000),
        ("Leather Wallet", "LeatherCraft", 300, 800),
        ("Sunglasses Premium", "EyeStyle", 500, 1500),
        ("Cotton Saree", "EthnicWear", 800, 2500),
        ("Sports T-Shirt", "SportyFeet", 300, 800),
        ("Formal Trousers", "StyleCo", 600, 1400),
        ("Winter Jacket", "WinterWear", 1500, 3500),
    ],
    "Home & Kitchen": [
        ("Mixer Grinder 750W", "HomeChef", 2500, 5000),
        ("Non-Stick Cookware Set", "KitchenPro", 1800, 4000),
        ("Water Purifier RO", "PureLife", 8000, 15000),
        ("Air Fryer Digital", "HomeChef", 3500, 7000),
        ("Microwave Oven", "KitchenPro", 6000, 12000),
        ("Vacuum Cleaner", "CleanHome", 4000, 8000),
        ("Induction Cooktop", "HomeChef", 2000, 4000),
        ("Electric Kettle", "QuickBoil", 800, 1800),
        ("Pressure Cooker 5L", "KitchenPro", 1500, 3000),
        ("Food Processor", "HomeChef", 3000, 6000),
    ],
    "Beauty & Health": [
        ("Face Cream Premium", "GlowUp", 200, 600),
        ("Hair Dryer Professional", "StylePro", 1000, 2500),
        ("Perfume Set", "FragranceX", 800, 2000),
        ("Vitamin Supplements", "HealthPlus", 400, 1000),
        ("Electric Shaver", "GroomPro", 1500, 3500),
        ("Skincare Kit", "GlowUp", 600, 1500),
        ("Hair Straightener", "StylePro", 800, 2000),
        ("Massage Gun", "RelaxPro", 2000, 5000),
        ("Fitness Tracker", "FitLife", 1500, 3500),
        ("Yoga Mat Premium", "FitLife", 500, 1200),
    ],
    "Books & Stationery": [
        ("Notebook Premium Set", "WriteRight", 150, 400),
        ("Pen Collection", "InkMaster", 200, 500),
        ("Study Guide Bundle", "EduBooks", 300, 800),
        ("Art Supplies Kit", "ArtPro", 500, 1200),
        ("Planner 2026", "WriteRight", 250, 600),
        ("Dictionary Set", "EduBooks", 400, 1000),
        ("Coloring Books Set", "ArtPro", 200, 500),
        ("Office Supplies Kit", "OfficePro", 350, 800),
        ("Calculator Scientific", "MathPro", 300, 700),
        ("Diary Premium", "WriteRight", 200, 500),
    ],
    "Sports & Outdoors": [
        ("Cricket Bat Professional", "SportsPro", 1500, 4000),
        ("Football Official", "SportsPro", 800, 2000),
        ("Badminton Set", "RacketPro", 600, 1500),
        ("Camping Tent 4-Person", "OutdoorX", 3000, 7000),
        ("Trekking Backpack", "AdventureGear", 1200, 3000),
        ("Gym Dumbbells Set", "FitStrong", 2000, 5000),
        ("Cycling Helmet", "SafeRide", 800, 2000),
        ("Swimming Goggles", "AquaPro", 300, 800),
        ("Tennis Racket", "RacketPro", 1000, 2500),
        ("Skipping Rope Pro", "FitLife", 200, 500),
    ],
}

REGIONS = {
    "North": 0.25,
    "South": 0.30,
    "West": 0.25,
    "East": 0.12,
    "Central": 0.08
}

CITIES = {
    "North": ["Delhi", "Jaipur", "Lucknow", "Chandigarh"],
    "South": ["Chennai", "Bangalore", "Hyderabad", "Kochi"],
    "East": ["Kolkata", "Guwahati", "Patna", "Bhubaneswar"],
    "West": ["Mumbai", "Pune", "Ahmedabad", "Surat"],
    "Central": ["Bhopal", "Nagpur", "Indore", "Raipur"],
}

PAYMENT_METHODS = {
    "UPI": 0.45,
    "Credit Card": 0.20,
    "Debit Card": 0.15,
    "COD": 0.12,
    "Net Banking": 0.05,
    "Wallet": 0.03
}

CUSTOMER_SEGMENTS = {
    "Regular": 0.45,
    "Budget": 0.30,
    "Premium": 0.18,
    "VIP": 0.07
}

SEASONS = {
    "Regular": 0.50,
    "Diwali Sale": 0.15,
    "Summer Sale": 0.12,
    "New Year Sale": 0.10,
    "Flash Sale": 0.08,
    "Clearance": 0.05
}


# ================================================================================
# ML MODEL LOADER
# ================================================================================

class MLPredictor:
    """
    Load and use trained ML models for predictions.
    
    SOLVES:
    - Problem 3: Risky Discount (Classification)
    - Problem 4: Wrong Pricing (Regression)
    - Problem 6: Late Detection (Real-time prediction)
    """
    
    def __init__(self, models_path):
        self.models_path = models_path
        self.risk_model = None
        self.profit_model = None
        self.label_encoders = None
        self.loaded = False
        self._load_models()
    
    def _load_models(self):
        """Load trained ML models from disk."""
        try:
            risk_model_path = os.path.join(self.models_path, "discount_risk_model.pkl")
            profit_model_path = os.path.join(self.models_path, "profit_predictor.pkl")
            encoders_path = os.path.join(self.models_path, "label_encoders.pkl")
            
            if os.path.exists(risk_model_path):
                self.risk_model = joblib.load(risk_model_path)
                # Disable parallel processing to avoid Windows multiprocessing issues
                self.risk_model.n_jobs = 1
                print("   ✅ Loaded: discount_risk_model.pkl (Random Forest Classifier)")
            
            if os.path.exists(profit_model_path):
                self.profit_model = joblib.load(profit_model_path)
                # Disable parallel processing to avoid Windows multiprocessing issues
                self.profit_model.n_jobs = 1
                print("   ✅ Loaded: profit_predictor.pkl (Random Forest Regressor)")
            
            if os.path.exists(encoders_path):
                self.label_encoders = joblib.load(encoders_path)
                print("   ✅ Loaded: label_encoders.pkl")
            
            self.loaded = (self.risk_model is not None)
            
        except Exception as e:
            print(f"   ⚠️ ML Models not loaded: {e}")
            self.loaded = False
    
    def encode_category(self, category):
        if self.label_encoders and 'Category' in self.label_encoders:
            try:
                return self.label_encoders['Category'].transform([category])[0]
            except:
                pass
        category_map = {
            "Electronics": 0, "Fashion": 1, "Home & Kitchen": 2,
            "Beauty & Health": 3, "Books & Stationery": 4, "Sports & Outdoors": 5
        }
        return category_map.get(category, 0)
    
    def encode_brand(self, brand):
        if self.label_encoders and 'Brand' in self.label_encoders:
            try:
                return self.label_encoders['Brand'].transform([brand])[0]
            except:
                pass
        return abs(hash(brand)) % 50
    
    def encode_region(self, region):
        if self.label_encoders and 'Region' in self.label_encoders:
            try:
                return self.label_encoders['Region'].transform([region])[0]
            except:
                pass
        region_map = {"North": 0, "South": 1, "East": 2, "West": 3, "Central": 4}
        return region_map.get(region, 0)
    
    def encode_segment(self, segment):
        if self.label_encoders and 'Customer_Segment' in self.label_encoders:
            try:
                return self.label_encoders['Customer_Segment'].transform([segment])[0]
            except:
                pass
        segment_map = {"Regular": 0, "Budget": 1, "Premium": 2, "VIP": 3}
        return segment_map.get(segment, 0)
    
    def encode_season(self, season):
        if self.label_encoders and 'Season' in self.label_encoders:
            try:
                return self.label_encoders['Season'].transform([season])[0]
            except:
                pass
        season_map = {
            "Regular": 0, "Diwali Sale": 1, "Summer Sale": 2,
            "New Year Sale": 3, "Flash Sale": 4, "Clearance": 5
        }
        return season_map.get(season, 0)
    
    def predict_risk(self, row_data):
        """
        PROBLEM 3 SOLUTION: Predict if discount is risky using ML.
        
        Algorithm: Random Forest Classifier
        - Input: Cost, MRP, Discount, Quantity, Category, etc.
        - Output: Is_Risky (True/False), Confidence (0-100%)
        
        WHY RANDOM FOREST?
        - 100 decision trees vote on the outcome
        - Handles both numerical and categorical features
        - Provides probability scores (confidence)
        """
        if not self.risk_model:
            return None, None
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                features = np.array([[
                    row_data['cost_price'],
                    row_data['mrp'],
                    row_data['discount'],
                    row_data['quantity'],
                    self.encode_category(row_data['category']),
                    self.encode_brand(row_data['brand']),
                    self.encode_region(row_data['region']),
                    self.encode_segment(row_data['customer_segment']),
                    self.encode_season(row_data['season']),
                    datetime.now().month
                ]])
                
                prediction = self.risk_model.predict(features)[0]
                probability = self.risk_model.predict_proba(features)[0]
                confidence = max(probability) * 100
                
                return bool(prediction), round(confidence, 2)
            
        except Exception as e:
            return None, None
    
    def predict_profit(self, row_data):
        """
        PROBLEM 4 SOLUTION: Predict expected profit using ML.
        
        Algorithm: Random Forest Regressor
        - Input: Same features as risk prediction
        - Output: Expected Profit Amount
        
        WHY RANDOM FOREST REGRESSOR?
        - Averages predictions from 100 trees
        - Handles non-linear price relationships
        - Robust to outliers in pricing data
        """
        if not self.profit_model:
            return None
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                features = np.array([[
                    row_data['cost_price'],
                    row_data['mrp'],
                    row_data['discount'],
                    row_data['quantity'],
                    self.encode_category(row_data['category']),
                    self.encode_brand(row_data['brand']),
                    self.encode_region(row_data['region']),
                    self.encode_segment(row_data['customer_segment']),
                    self.encode_season(row_data['season']),
                    datetime.now().month
                ]])
                
                predicted_profit = self.profit_model.predict(features)[0]
                return round(float(predicted_profit), 2)
            
        except Exception as e:
            return None


# ================================================================================
# HELPER FUNCTIONS
# ================================================================================

def weighted_choice(choices_dict):
    """Select item based on weighted probability."""
    items = list(choices_dict.keys())
    weights = list(choices_dict.values())
    return random.choices(items, weights=weights, k=1)[0]


def generate_transaction(txn_id, ml_predictor):
    """
    Generate a single transaction with ALL problem solutions applied:
    
    - PROBLEM 1: Calculates Max_Safe_Discount
    - PROBLEM 2: Calculates Profit/Loss
    - PROBLEM 3: ML predicts risky discount
    - PROBLEM 4: ML predicts expected profit
    - PROBLEM 5: Category info for aggregation
    - PROBLEM 6: Real-time detection (immediate ML prediction)
    """
    
    # Select category and product
    category = weighted_choice(CATEGORIES)
    product_info = random.choice(PRODUCTS[category])
    product_name, brand, base_cost, mrp = product_info
    
    # Cost variation (±15%)
    cost_price = base_cost * random.uniform(0.85, 1.15)
    
    # Season affects discount
    season = weighted_choice(SEASONS)
    
    # Discount logic based on season
    if season == "Clearance":
        discount = random.uniform(45, 75)
    elif season == "Flash Sale":
        discount = random.uniform(35, 60)
    elif season in ["Diwali Sale", "New Year Sale"]:
        discount = random.uniform(20, 45)
    elif season == "Summer Sale":
        discount = random.uniform(15, 35)
    else:
        discount = random.uniform(5, 25)
    
    # 12% chance of risky discount (to create problem scenarios)
    if random.random() < 0.12:
        discount = random.uniform(55, 80)
    
    discount = round(min(discount, 85), 2)
    
    # Calculate selling price and quantity
    selling_price = mrp * (1 - discount / 100)
    quantity = random.choices([1, 2, 3, 4, 5], weights=[50, 25, 15, 7, 3], k=1)[0]
    
    # =============================================
    # PROBLEM 2 SOLUTION: Calculate Profit/Loss
    # =============================================
    revenue = round(selling_price * quantity, 2)
    total_cost = round(cost_price * quantity, 2)
    profit = round(revenue - total_cost, 2)
    profit_margin = round((profit / revenue) * 100, 2) if revenue > 0 else 0
    profit_status = "Profit" if profit > 0 else "Loss"
    loss_amount = abs(profit) if profit < 0 else 0
    
    # =============================================
    # PROBLEM 1 SOLUTION: Calculate Max Safe Discount
    # Formula: 100 - (Cost%/MRP × 100) - 5% margin
    # =============================================
    cost_pct = (cost_price / mrp) * 100
    max_safe_discount = round(100 - cost_pct - 5, 2)  # 5% safety margin
    max_safe_discount = max(0, min(max_safe_discount, 70))
    is_discount_safe = "Yes" if discount <= max_safe_discount else "No"
    
    # =============================================
    # Risk Level (Rule-based backup)
    # =============================================
    discount_excess = discount - max_safe_discount
    if discount_excess <= 0:
        risk_level = "Safe"
        risk_score = random.randint(0, 25)
    elif discount_excess <= 10:
        risk_level = "Low Risk"
        risk_score = random.randint(26, 50)
    elif discount_excess <= 20:
        risk_level = "Medium Risk"
        risk_score = random.randint(51, 75)
    else:
        risk_level = "High Risk"
        risk_score = random.randint(76, 100)
    
    # Other fields
    region = weighted_choice(REGIONS)
    city = random.choice(CITIES[region])
    customer_segment = weighted_choice(CUSTOMER_SEGMENTS)
    payment_method = weighted_choice(PAYMENT_METHODS)
    
    # =============================================
    # PROBLEM 3, 4, 6 SOLUTION: ML Predictions
    # Real-time prediction BEFORE transaction completes
    # =============================================
    row_data = {
        'cost_price': cost_price,
        'mrp': mrp,
        'discount': discount,
        'quantity': quantity,
        'category': category,
        'brand': brand,
        'region': region,
        'customer_segment': customer_segment,
        'season': season
    }
    
    # ML Risk Prediction (Problem 3 & 6)
    ml_is_risky, ml_confidence = ml_predictor.predict_risk(row_data)
    
    # ML Profit Prediction (Problem 4)
    ml_predicted_profit = ml_predictor.predict_profit(row_data)
    
    if ml_is_risky is not None:
        ml_risk_label = "ML_Risky" if ml_is_risky else "ML_Safe"
    else:
        ml_risk_label = "N/A"
        ml_confidence = 0
    
    if ml_predicted_profit is None:
        ml_predicted_profit = 0
    
    # Current timestamp
    order_date = datetime.now()
    
    return {
        'Order_ID': f"ORD{txn_id:06d}",
        'Order_Date': order_date.strftime('%Y-%m-%d %H:%M:%S'),
        'Product_ID': f"PROD{abs(hash(product_name)) % 10000:04d}",
        'Product_Name': product_name,
        'Category': category,
        'Brand': brand,
        'Cost_Price': round(cost_price, 2),
        'MRP': mrp,
        'Discount_Percentage': discount,
        'Selling_Price': round(selling_price, 2),
        'Quantity': quantity,
        'Region': region,
        'City': city,
        'Customer_ID': f"CUST{random.randint(1, 50000):05d}",
        'Customer_Segment': customer_segment,
        'Payment_Method': payment_method,
        'Customer_Rating': round(random.uniform(2.5, 5.0), 1),
        'Review_Count': random.randint(5, 1000),
        'Delivery_Days': random.randint(1, 10),
        'Return_Status': random.choice(["No", "No", "No", "No", "Yes"]),
        'Season': season,
        'Revenue': revenue,
        'Total_Cost': total_cost,
        'Profit': profit,
        'Profit_Margin_Percent': profit_margin,
        'Profit_Status': profit_status,
        'Max_Safe_Discount': max_safe_discount,
        'Is_Discount_Safe': is_discount_safe,
        'Discount_Risk_Level': risk_level,
        'Risk_Score': risk_score,
        'Loss_Amount': loss_amount,
        'ML_Risk_Prediction': ml_risk_label,
        'ML_Confidence': ml_confidence if ml_confidence else 0,
        'ML_Predicted_Profit': ml_predicted_profit,
        'Created_At': order_date.strftime('%Y-%m-%d %H:%M:%S')
    }


# ================================================================================
# DATABASE FUNCTIONS
# ================================================================================

def create_database():
    """Create MySQL database, table and views for all 6 problem solutions."""
    
    try:
        # Connect without database first
        conn = mysql.connector.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password']
        )
        cursor = conn.cursor()
        
        # Create database
        cursor.execute("CREATE DATABASE IF NOT EXISTS ecommerce_analytics")
        cursor.execute("USE ecommerce_analytics")
        
        # Check if table exists - DON'T drop existing data!
        cursor.execute("SHOW TABLES LIKE 'orders'")
        table_exists = cursor.fetchone() is not None
        
        if not table_exists:
            # Create main orders table with ALL fields for problem solving
            cursor.execute("""
                CREATE TABLE orders (
                id INT AUTO_INCREMENT PRIMARY KEY,
                Order_ID VARCHAR(20) UNIQUE,
                Order_Date DATETIME,
                Product_ID VARCHAR(20),
                Product_Name VARCHAR(100),
                Category VARCHAR(50),
                Brand VARCHAR(50),
                Cost_Price DECIMAL(12,2),
                MRP DECIMAL(12,2),
                Discount_Percentage DECIMAL(5,2),
                Selling_Price DECIMAL(12,2),
                Quantity INT,
                Region VARCHAR(20),
                City VARCHAR(50),
                Customer_ID VARCHAR(20),
                Customer_Segment VARCHAR(20),
                Payment_Method VARCHAR(20),
                Customer_Rating DECIMAL(3,1),
                Review_Count INT,
                Delivery_Days INT,
                Return_Status VARCHAR(10),
                Season VARCHAR(30),
                Revenue DECIMAL(12,2),
                Total_Cost DECIMAL(12,2),
                Profit DECIMAL(12,2),
                Profit_Margin_Percent DECIMAL(8,2),
                Profit_Status VARCHAR(10),
                Max_Safe_Discount DECIMAL(5,2),
                Is_Discount_Safe VARCHAR(5),
                Discount_Risk_Level VARCHAR(20),
                Risk_Score INT,
                Loss_Amount DECIMAL(12,2),
                ML_Risk_Prediction VARCHAR(20),
                ML_Confidence DECIMAL(5,2),
                ML_Predicted_Profit DECIMAL(12,2),
                Created_At DATETIME DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_category (Category),
                INDEX idx_risk (Discount_Risk_Level),
                INDEX idx_date (Order_Date),
                INDEX idx_region (Region),
                INDEX idx_profit_status (Profit_Status),
                INDEX idx_created (Created_At)
            )
        """)
            print("   ✅ Table created: orders")
        else:
            print("   ✅ Table exists: orders (keeping existing data)")
        
        # =============================================
        # PROBLEM 5 SOLUTION: Category Performance Views
        # =============================================
        # NOTE: Using IFNULL/COALESCE for OLE DB/ODBC compatibility with Power BI
        # NOTE: Row_ID added for Power BI relationship compatibility
        cursor.execute("""
            CREATE OR REPLACE VIEW category_performance AS
            SELECT 
                ROW_NUMBER() OVER (ORDER BY Category) as Row_ID,
                Category,
                CAST(COUNT(*) AS SIGNED) as Total_Orders,
                CAST(IFNULL(SUM(Revenue), 0) AS DECIMAL(15,2)) as Total_Revenue,
                CAST(IFNULL(SUM(Profit), 0) AS DECIMAL(15,2)) as Total_Profit,
                CAST(IFNULL(SUM(Loss_Amount), 0) AS DECIMAL(15,2)) as Total_Loss,
                CAST(IFNULL(AVG(Discount_Percentage), 0) AS DECIMAL(8,2)) as Avg_Discount,
                CAST(IFNULL(AVG(Profit_Margin_Percent), 0) AS DECIMAL(8,2)) as Avg_Margin,
                CAST(SUM(CASE WHEN Profit_Status = 'Loss' THEN 1 ELSE 0 END) AS SIGNED) as Loss_Count,
                CAST(SUM(CASE WHEN Discount_Risk_Level != 'Safe' THEN 1 ELSE 0 END) AS SIGNED) as Risky_Count
            FROM orders
            GROUP BY Category
        """)
        
        # Category Summary View (alias for Power BI compatibility)
        cursor.execute("""
            CREATE OR REPLACE VIEW category_summary AS
            SELECT 
                ROW_NUMBER() OVER (ORDER BY Category) as Row_ID,
                Category,
                CAST(COUNT(*) AS SIGNED) as Total_Orders,
                CAST(IFNULL(SUM(Revenue), 0) AS DECIMAL(15,2)) as Total_Revenue,
                CAST(IFNULL(SUM(Profit), 0) AS DECIMAL(15,2)) as Total_Profit,
                CAST(IFNULL(SUM(Loss_Amount), 0) AS DECIMAL(15,2)) as Total_Loss,
                CAST(IFNULL(AVG(Discount_Percentage), 0) AS DECIMAL(8,2)) as Avg_Discount,
                CAST(IFNULL(AVG(Profit_Margin_Percent), 0) AS DECIMAL(8,2)) as Avg_Margin
            FROM orders
            GROUP BY Category
        """)
        
        # Risk Analysis View
        cursor.execute("""
            CREATE OR REPLACE VIEW risk_analysis AS
            SELECT 
                ROW_NUMBER() OVER (ORDER BY Discount_Risk_Level) as Row_ID,
                Discount_Risk_Level,
                CAST(COUNT(*) AS SIGNED) as Order_Count,
                CAST(IFNULL(SUM(Revenue), 0) AS DECIMAL(15,2)) as Total_Revenue,
                CAST(IFNULL(SUM(Profit), 0) AS DECIMAL(15,2)) as Total_Profit,
                CAST(IFNULL(SUM(Loss_Amount), 0) AS DECIMAL(15,2)) as Total_Loss,
                CAST(IFNULL(AVG(Discount_Percentage), 0) AS DECIMAL(8,2)) as Avg_Discount
            FROM orders
            GROUP BY Discount_Risk_Level
        """)
        
        # Daily Trend View (without ORDER BY for view compatibility)
        cursor.execute("""
            CREATE OR REPLACE VIEW daily_trends AS
            SELECT 
                ROW_NUMBER() OVER (ORDER BY CAST(Order_Date AS DATE)) as Row_ID,
                CAST(Order_Date AS DATE) as Order_Day,
                CAST(COUNT(*) AS SIGNED) as Order_Count,
                CAST(IFNULL(SUM(Revenue), 0) AS DECIMAL(15,2)) as Total_Revenue,
                CAST(IFNULL(SUM(Profit), 0) AS DECIMAL(15,2)) as Total_Profit,
                CAST(IFNULL(SUM(Loss_Amount), 0) AS DECIMAL(15,2)) as Total_Loss
            FROM orders
            GROUP BY CAST(Order_Date AS DATE)
        """)
        
        # Daily Summary View (alias for Power BI compatibility)
        cursor.execute("""
            CREATE OR REPLACE VIEW daily_summary AS
            SELECT 
                ROW_NUMBER() OVER (ORDER BY CAST(Order_Date AS DATE)) as Row_ID,
                CAST(Order_Date AS DATE) as Order_Day,
                CAST(COUNT(*) AS SIGNED) as Order_Count,
                CAST(IFNULL(SUM(Revenue), 0) AS DECIMAL(15,2)) as Total_Revenue,
                CAST(IFNULL(SUM(Profit), 0) AS DECIMAL(15,2)) as Total_Profit,
                CAST(IFNULL(SUM(Loss_Amount), 0) AS DECIMAL(15,2)) as Total_Loss,
                CAST(IFNULL(AVG(Discount_Percentage), 0) AS DECIMAL(8,2)) as Avg_Discount
            FROM orders
            GROUP BY CAST(Order_Date AS DATE)
        """)
        
        # Loss-Making Products View (Problem 2)
        cursor.execute("""
            CREATE OR REPLACE VIEW loss_making_products AS
            SELECT 
                ROW_NUMBER() OVER (ORDER BY Product_Name) as Row_ID,
                Product_Name,
                Category,
                CAST(COUNT(*) AS SIGNED) as Loss_Count,
                CAST(IFNULL(SUM(Loss_Amount), 0) AS DECIMAL(15,2)) as Total_Loss,
                CAST(IFNULL(AVG(Discount_Percentage), 0) AS DECIMAL(8,2)) as Avg_Discount_When_Loss
            FROM orders
            WHERE Profit_Status = 'Loss'
            GROUP BY Product_Name, Category
        """)
        
        # ML Prediction Accuracy View (Problem 6)
        cursor.execute("""
            CREATE OR REPLACE VIEW ml_accuracy AS
            SELECT 
                ROW_NUMBER() OVER (ORDER BY ML_Risk_Prediction, Discount_Risk_Level) as Row_ID,
                ML_Risk_Prediction,
                Discount_Risk_Level as Actual_Risk,
                CAST(COUNT(*) AS SIGNED) as Count,
                CAST(IFNULL(AVG(ML_Confidence), 0) AS DECIMAL(8,2)) as Avg_Confidence
            FROM orders
            WHERE ML_Risk_Prediction != 'N/A'
            GROUP BY ML_Risk_Prediction, Discount_Risk_Level
        """)
        
        conn.commit()
        cursor.close()
        conn.close()
        
        print("   ✅ Database created: ecommerce_analytics")
        print("   ✅ Views created: category_performance, category_summary, risk_analysis, daily_trends, daily_summary, loss_making_products, ml_accuracy")
        return True
        
    except Error as e:
        print(f"   ❌ MySQL Error: {e}")
        print("\n   💡 Make sure MySQL is running and credentials are correct!")
        return False


def get_next_order_id():
    """Get the next available order ID from MySQL."""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(id) FROM orders")
        result = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        return (result or 0) + 1
    except:
        return 1


def insert_transactions(transactions):
    """Insert transactions into MySQL database."""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        
        insert_sql = """
            INSERT INTO orders (
                Order_ID, Order_Date, Product_ID, Product_Name, Category, Brand,
                Cost_Price, MRP, Discount_Percentage, Selling_Price, Quantity,
                Region, City, Customer_ID, Customer_Segment, Payment_Method,
                Customer_Rating, Review_Count, Delivery_Days, Return_Status,
                Season, Revenue, Total_Cost, Profit, Profit_Margin_Percent,
                Profit_Status, Max_Safe_Discount, Is_Discount_Safe,
                Discount_Risk_Level, Risk_Score, Loss_Amount,
                ML_Risk_Prediction, ML_Confidence, ML_Predicted_Profit, Created_At
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s
            )
        """
        
        for txn in transactions:
            cursor.execute(insert_sql, (
                txn['Order_ID'], txn['Order_Date'], txn['Product_ID'], txn['Product_Name'],
                txn['Category'], txn['Brand'], txn['Cost_Price'], txn['MRP'],
                txn['Discount_Percentage'], txn['Selling_Price'], txn['Quantity'],
                txn['Region'], txn['City'], txn['Customer_ID'], txn['Customer_Segment'],
                txn['Payment_Method'], txn['Customer_Rating'], txn['Review_Count'],
                txn['Delivery_Days'], txn['Return_Status'], txn['Season'],
                txn['Revenue'], txn['Total_Cost'], txn['Profit'], txn['Profit_Margin_Percent'],
                txn['Profit_Status'], txn['Max_Safe_Discount'], txn['Is_Discount_Safe'],
                txn['Discount_Risk_Level'], txn['Risk_Score'], txn['Loss_Amount'],
                txn['ML_Risk_Prediction'], txn['ML_Confidence'], txn['ML_Predicted_Profit'],
                txn['Created_At']
            ))
        
        conn.commit()
        cursor.close()
        conn.close()
        return True
        
    except Error as e:
        print(f"   ❌ Insert Error: {e}")
        return False


def get_stats():
    """Get current database statistics."""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM orders")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT SUM(Revenue), SUM(Profit), SUM(Loss_Amount) FROM orders")
        stats = cursor.fetchone()
        
        cursor.execute("""
            SELECT Discount_Risk_Level, COUNT(*) 
            FROM orders 
            GROUP BY Discount_Risk_Level
        """)
        risk_dist = dict(cursor.fetchall())
        
        cursor.close()
        conn.close()
        
        return {
            'total_records': total,
            'total_revenue': float(stats[0] or 0),
            'total_profit': float(stats[1] or 0),
            'total_loss': float(stats[2] or 0),
            'risk_distribution': risk_dist
        }
    except:
        return {'total_records': 0, 'total_revenue': 0, 'total_profit': 0, 'total_loss': 0, 'risk_distribution': {}}


# ================================================================================
# MAIN FUNCTION - CONTINUOUS DATA GENERATION
# ================================================================================

def run_continuous_generation():
    """
    Main loop that generates data every 60 seconds.
    This is what Power BI connects to for live data.
    
    SOLVES ALL 6 PROBLEMS in real-time!
    """
    
    print("=" * 75)
    print("🚀 E-COMMERCE REAL-TIME DATA GENERATOR (MySQL + ML)")
    print("=" * 75)
    print("""
    ┌────────────────────────────────────────────────────────────────────────┐
    │  🎯 PROBLEMS BEING SOLVED:                                              │
    │  ├── Problem 1: Discount Problem → Max_Safe_Discount calculation       │
    │  ├── Problem 2: Loss-Making → Profit/Loss tracking                     │
    │  ├── Problem 3: Risky Discount → ML Classification (Random Forest)     │
    │  ├── Problem 4: Wrong Pricing → ML Profit Prediction                   │
    │  ├── Problem 5: Category Performance → MySQL Views                     │
    │  └── Problem 6: Late Detection → Real-time ML predictions              │
    └────────────────────────────────────────────────────────────────────────┘
    """)
    print(f"    📊 Database: MySQL (ecommerce_analytics)")
    print(f"    ⏱️  Interval: {INTERVAL_SECONDS} seconds")
    print(f"    📈 Rows per batch: {ROWS_PER_BATCH}")
    
    # Create database
    print("\n📦 Setting up MySQL database...")
    if not create_database():
        print("\n❌ Failed to create database. Check MySQL connection.")
        return
    
    # Load ML models
    print("\n🤖 Loading ML Models...")
    ml_predictor = MLPredictor(MODELS_PATH)
    
    if ml_predictor.loaded:
        print("   ✅ ML predictions enabled!")
    else:
        print("   ⚠️ ML predictions disabled (models not found)")
    
    print("\n" + "=" * 75)
    print("🔄 Starting continuous data generation...")
    print("   Press Ctrl+C to stop")
    print("=" * 75)
    
    cycle = 0
    
    try:
        while True:
            cycle += 1
            cycle_start = time.time()
            
            # Get next order ID
            next_id = get_next_order_id()
            
            # Generate transactions
            transactions = []
            for i in range(ROWS_PER_BATCH):
                txn = generate_transaction(next_id + i, ml_predictor)
                transactions.append(txn)
            
            # Insert to database
            if not insert_transactions(transactions):
                print("   ⚠️ Insert failed, retrying next cycle...")
                time.sleep(INTERVAL_SECONDS)
                continue
            
            # Get stats
            stats = get_stats()
            
            # Calculate batch metrics
            batch_profit = sum(t['Profit'] for t in transactions if t['Profit'] > 0)
            batch_loss = sum(t['Loss_Amount'] for t in transactions)
            risky_count = sum(1 for t in transactions if t['Discount_Risk_Level'] != 'Safe')
            ml_risky = sum(1 for t in transactions if t['ML_Risk_Prediction'] == 'ML_Risky')
            
            # Print status
            print(f"\n┌─ Cycle {cycle} @ {datetime.now().strftime('%H:%M:%S')} {'─' * 50}")
            print(f"│  ✅ Added {ROWS_PER_BATCH} new transactions (ID: {next_id} - {next_id + ROWS_PER_BATCH - 1})")
            print(f"│  💰 Batch: +₹{batch_profit:,.0f} profit | -₹{batch_loss:,.0f} loss")
            print(f"│  ⚠️  Risky: {risky_count} risky discounts | ML flagged: {ml_risky}")
            print(f"│  📈 Total Records: {stats['total_records']:,}")
            print(f"│  💵 Total Revenue: ₹{stats['total_revenue']:,.2f}")
            print(f"│  📊 Total Profit:  ₹{stats['total_profit']:,.2f}")
            print(f"└─ {'─' * 65}")
            
            # Wait for next cycle
            elapsed = time.time() - cycle_start
            wait_time = max(0, INTERVAL_SECONDS - elapsed)
            
            if wait_time > 0:
                print(f"\n⏱️  Next batch in {wait_time:.0f} seconds...")
                time.sleep(wait_time)
    
    except KeyboardInterrupt:
        print("\n\n" + "=" * 75)
        print("⏹️  Stopped by user")
        
        # Final stats
        stats = get_stats()
        print(f"\n📊 Final Statistics:")
        print(f"   Total Records: {stats['total_records']:,}")
        print(f"   Total Revenue: ₹{stats['total_revenue']:,.2f}")
        print(f"   Total Profit:  ₹{stats['total_profit']:,.2f}")
        print(f"   Total Loss:    ₹{stats['total_loss']:,.2f}")
        print(f"\n   Risk Distribution: {stats['risk_distribution']}")
        print("\n" + "=" * 75)


def generate_initial_data(num_records=1000):
    """Generate initial historical data."""
    
    print("=" * 75)
    print("📊 GENERATING INITIAL HISTORICAL DATA")
    print("=" * 75)
    
    # Create database
    if not create_database():
        return
    
    # Load ML models
    print("\n🤖 Loading ML Models...")
    ml_predictor = MLPredictor(MODELS_PATH)
    
    print(f"\n🔄 Generating {num_records:,} historical records...")
    
    batch_size = 100
    transactions = []
    
    for i in range(1, num_records + 1):
        txn = generate_transaction(i, ml_predictor)
        transactions.append(txn)
        
        if i % batch_size == 0:
            insert_transactions(transactions)
            print(f"   Inserted {i:,} / {num_records:,} records...")
            transactions = []
    
    # Insert remaining
    if transactions:
        insert_transactions(transactions)
    
    stats = get_stats()
    print(f"\n✅ Initial data generated!")
    print(f"   Total Records: {stats['total_records']:,}")
    print(f"   Total Revenue: ₹{stats['total_revenue']:,.2f}")
    print(f"   Total Profit:  ₹{stats['total_profit']:,.2f}")
    print(f"   Database: MySQL (ecommerce_analytics)")
    print("\n" + "=" * 75)


# ================================================================================
# ENTRY POINT
# ================================================================================

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--init":
        # Generate initial historical data
        num = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
        generate_initial_data(num)
    else:
        # Run continuous generation
        run_continuous_generation()
