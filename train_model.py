import pandas as pd
import pickle
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import os

class ModelTrainer:
    def __init__(self):
        self.properties = None
        self.model = None
        
    def load_data(self, filepath='data/properties.csv'):
        
        self.properties = pd.read_csv(filepath)
        
        # Clean bhk_list column
        def parse_bhk(bhk_str):
            try:
                return json.loads(bhk_str.replace("'", '"'))
            except:
                return []
        
        self.properties['bhk_list'] = self.properties['bhk_list'].apply(parse_bhk)
        print(f"Loaded {len(self.properties)} properties")
        return self.properties
    
    def create_training_data(self):
        queries = []
        intents = []
        
        # Generate diverse training examples
        for _, prop in self.properties.iterrows():
            city = prop['city']
            locality = prop['locality_cleaned']
            bhks = prop['bhk_list']
            min_price = prop['min_price_lac']
            max_price = prop['max_price_lac']
            status = prop['possession_status']
            
            # City queries
            if pd.notna(city) and city:
                queries.extend([
                    f"properties in {city}",
                    f"show me flats in {city}",
                    f"find apartments in {city}"
                ])
                intents.extend(['city'] * 3)
            
            # BHK queries
            if bhks:
                for bhk in bhks:
                    queries.extend([
                        f"{bhk} bhk apartment",
                        f"{bhk} bedroom flat",
                        f"find {bhk} bhk"
                    ])
                    intents.extend(['bhk'] * 3)
            
            # Price queries (only if valid prices exist)
            if pd.notna(min_price) and pd.notna(max_price):
                queries.extend([
                    f"properties under {int(max_price)} lakhs",
                    f"budget {int(min_price)} to {int(max_price)} lakhs",
                    f"flats below {int(max_price)} lakhs"
                ])
                intents.extend(['price'] * 3)
            
            # Locality queries
            if pd.notna(locality) and locality:
                queries.extend([
                    f"properties in {locality}",
                    f"apartments near {locality}"
                ])
                intents.extend(['locality'] * 2)
            
            # Status queries
            if pd.notna(status) and status:
                queries.extend([
                    f"{status} properties",
                    f"show {status} flats"
                ])
                intents.extend(['status'] * 2)
        
        # Add general queries
        general = [
            ("hello", "greeting"),
            ("hi", "greeting"),
            ("show all properties", "all"),
            ("list properties", "all"),
            ("what do you have", "all")
        ]
        
        for q, i in general:
            queries.append(q)
            intents.append(i)
        
        print(f"Generated {len(queries)} training examples")
        return queries, intents
    
    def train(self):
        queries, intents = self.create_training_data()
        
        # Create pipeline with TF-IDF and Naive Bayes
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=500)),
            ('clf', MultinomialNB())
        ])
        
        self.model.fit(queries, intents)
        print("Model trained successfully")
    
    def save_model(self):
        os.makedirs('models', exist_ok=True)
        
        model_data = {
            'model': self.model,
            'properties': self.properties
        }
        
        with open('models/trained_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        print("Model saved to models/trained_model.pkl")

if __name__ == "__main__":
    print("=== Training Real Estate Chatbot Model ===\n")
    
    trainer = ModelTrainer()
    trainer.load_data()
    trainer.train()
    trainer.save_model()
    
    print("\nTraining complete!.")