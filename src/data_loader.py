import pandas as pd
import os

def load_data(file_path):
    """بتقرأ الداتا الخام من مسار الملف"""
    print(f"📥 Loading raw data from: {file_path}")
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df):
    """بتنضف الداتا وتجهزها للموديل"""
    print("🧹 Cleaning and preprocessing data...")
    
    # 1. بنشيل العواميد اللي ملهاش لازمة في التوقع
    columns_to_drop = ['RowNumber', 'CustomerId', 'Surname']
    df_cleaned = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')
    
    # 2. بنحول العواميد النصية لأرقام (Encoding)
    if 'Geography' in df_cleaned.columns and 'Gender' in df_cleaned.columns:
        df_cleaned = pd.get_dummies(df_cleaned, columns=['Geography', 'Gender'], drop_first=True)
    
    return df_cleaned

def save_data(df, output_path):
    """بتحفظ الداتا النظيفة في فولدر processed"""
    # نتأكد إن الفولدر موجود، ولو مش موجود نعمله
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"✅ Processed data saved successfully to: {output_path}")

# الجزء ده عشان لو شغلنا الملف ده لوحده يجرب الداتا
if __name__ == "__main__":
    # عدل المسارات دي حسب اسم ملف الداتا بتاعك
    RAW_DATA_PATH = "../data/raw/Churn_Modelling.csv" 
    PROCESSED_DATA_PATH = "../data/processed/cleaned_churn_data.csv"
    
    try:
        # بنشغل السايكل كلها
        raw_df = load_data(RAW_DATA_PATH)
        clean_df = preprocess_data(raw_df)
        save_data(clean_df, PROCESSED_DATA_PATH)
        
        print(f"📊 Final Data Shape: {clean_df.shape}")
    except FileNotFoundError:
        print("🚨 Error: Raw data file not found. Make sure the path is correct!")
    except Exception as e:
        print(f"🚨 An unexpected error occurred: {e}")