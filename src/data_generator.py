import pandas as pd
import numpy as np
from faker import Faker
import random
import os

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)
fake = Faker()

def generate_customer_data(num_records=5000):
    """
    Simulates customer data for a subscription-based service (like telecom or SaaS).
    Includes realistic correlations between features.
    """
    print(f"Generating {num_records} synthetic customer records...")
    
    data = []
    
    for _ in range(num_records):
        customer_id = fake.uuid4()
        age = np.random.randint(18, 75)
        gender = random.choice(['Male', 'Female'])
        
        # Location
        location = random.choice(['Urban', 'Suburban', 'Rural'])
        
        # Tenure in months (0 to 72)
        tenure = np.random.randint(0, 73)
        
        # Contract Type: longer tenure usually means longer contracts
        if tenure < 12:
            contract_type = random.choices(['Month-to-Month', 'One Year'], weights=[0.8, 0.2])[0]
        else:
            contract_type = random.choices(['Month-to-Month', 'One Year', 'Two Year'], weights=[0.3, 0.4, 0.3])[0]
            
        # Monthly charges (between $20 and $120)
        monthly_charges = round(np.random.uniform(20.0, 120.0), 2)
        
        # Total charges (roughly tenure * monthly_charges + some noise)
        if tenure == 0:
            total_charges = monthly_charges
        else:
            total_charges = round(monthly_charges * tenure * np.random.uniform(0.95, 1.05), 2)
            
        # Services used
        internet_service = random.choice(['Fiber Optic', 'DSL', 'No'])
        tech_support = 'Yes' if internet_service != 'No' and random.random() > 0.6 else 'No'
        streaming_tv = 'Yes' if internet_service != 'No' and random.random() > 0.5 else 'No'
        streaming_movies = 'Yes' if internet_service != 'No' and random.random() > 0.5 else 'No'
        
        # Payment Method
        payment_method = random.choice(['Electronic Check', 'Mailed Check', 'Bank Transfer', 'Credit Card'])
        
        # Customer Service Calls (0 to 5)
        # Higher calls might correlate with dissatisfaction
        customer_service_calls = np.random.poisson(lam=1.5)
        customer_service_calls = min(5, customer_service_calls)
        
        # Churn Probability Logic (Simulation Rules)
        churn_prob = 0.1 # Base churn probability
        
        if contract_type == 'Month-to-Month':
            churn_prob += 0.25
        elif contract_type == 'Two Year':
            churn_prob -= 0.1
            
        if tech_support == 'No' and internet_service != 'No':
            churn_prob += 0.15
            
        if monthly_charges > 80:
            churn_prob += 0.1
            
        if customer_service_calls > 3:
            churn_prob += 0.2
            
        if tenure < 6:
            churn_prob += 0.2
        elif tenure > 24:
            churn_prob -= 0.15
            
        # Add some random noise
        churn_prob += np.random.normal(0, 0.05)
        
        # Final Churn determination
        churn = 'Yes' if random.random() < churn_prob else 'No'
        
        data.append({
            'CustomerID': customer_id,
            'Age': age,
            'Gender': gender,
            'Location': location,
            'Tenure': tenure,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges,
            'ContractType': contract_type,
            'InternetService': internet_service,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'PaymentMethod': payment_method,
            'CustomerServiceCalls': customer_service_calls,
            'Churn': churn
        })
        
    df = pd.DataFrame(data)
    
    # Create data directory if it doesn't exist
    os.makedirs('../data', exist_ok=True)
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'customer_churn_data.csv')
    df.to_csv(output_path, index=False)
    print(f"Data successfully generated and saved to {output_path}")
    print(f"Dataset Shape: {df.shape}")
    print(f"Churn Distribution:\n{df['Churn'].value_counts(normalize=True)}")
    
    return df

if __name__ == "__main__":
    generate_customer_data(5000)
