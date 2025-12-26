import pandas as pd
import numpy as np

def generate_synthetic_data(num_records=5000):
    print(f"Generating {num_records} synthetic records...")
    np.random.seed(42)
    
    data = {
        'business_id': range(1, num_records + 1),
        'annual_revenue': np.random.uniform(50000, 5000000, num_records),
        'years_in_business': np.random.randint(1, 25, num_records),
        'debt_to_income_ratio': np.random.uniform(0.1, 1.2, num_records),
        'repayment_history': np.random.choice(['Good', 'Fair', 'Poor'], num_records, p=[0.6, 0.3, 0.1]),
        'industry_risk_factor': np.random.uniform(0.5, 2.0, num_records)
    }
    
    df = pd.DataFrame(data)
    
    # Synthetic Logic for Target Variable (default_flag)
    # Base probability
    df['default_prob'] = 0.05
    
    # Logic: High DTI and Poor History increases default probability drastically
    high_risk_mask = (df['debt_to_income_ratio'] > 0.6) & (df['repayment_history'] == 'Poor')
    df.loc[high_risk_mask, 'default_prob'] = 0.85
    
    # Logic: Low revenue and young business increases probability slightly
    startup_risk_mask = (df['annual_revenue'] < 100000) & (df['years_in_business'] < 2)
    df.loc[startup_risk_mask, 'default_prob'] += 0.25
    
    # Generate binary target based on probability
    df['default_flag'] = np.random.rand(num_records) < df['default_prob']
    df['default_flag'] = df['default_flag'].astype(int)
    
    print("Data generation complete.")
    print(f"Default Rate: {df['default_flag'].mean():.2%}")
    print("\nSample Data:")
    print(df.head())
    
    return df

if __name__ == "__main__":
    df_credit = generate_synthetic_data()
    # Save to current working directory or artifact location
    output_path = 'business_credit_data.csv' 
    df_credit.to_csv(output_path, index=False)
    print(f"\nSaved dataset to: {output_path}")
