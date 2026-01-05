import pickle
import re
import json
import pandas as pd

class RealEstateChatbot:
    def __init__(self):
        self.model = None
        self.properties = None
        self.load_model()
    
    def load_model(self):
        try:
            with open('models/trained_model.pkl', 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.properties = data['properties']
            print("Model loaded successfully")
        except FileNotFoundError:
            print("Model not found. Please run 'python train_model.py' first")
            raise
    
    def extract_entities(self, query):
        query_lower = query.lower()
        
        entities = {
            'city': None,
            'bhk': None,
            'min_price': None,
            'max_price': None,
            'locality': None,
            'status': None
        }
        
        # Extract city
        cities = self.properties['city'].unique()
        for city in cities:
            if city.lower() in query_lower:
                entities['city'] = city
                break
        
        # Extract BHK
        bhk_match = re.search(r'(\d+)\s*bhk', query_lower)
        if bhk_match:
            entities['bhk'] = int(bhk_match.group(1))
        
        # Extract price
        price_match = re.search(r'(\d+)\s*(?:lakhs?|lacs?)', query_lower)
        if price_match:
            price = int(price_match.group(1))
            if 'under' in query_lower or 'below' in query_lower:
                entities['max_price'] = price
            elif 'above' in query_lower or 'over' in query_lower:
                entities['min_price'] = price
            else:
                entities['max_price'] = price
        
        # Extract locality
        localities = self.properties['locality_cleaned'].unique()
        for locality in localities:
            if str(locality).lower() in query_lower:
                entities['locality'] = locality
                break
        
        # Extract status
        if 'ready' in query_lower or 'move' in query_lower:
            entities['status'] = 'Ready to Move'
        elif 'construction' in query_lower or 'upcoming' in query_lower:
            entities['status'] = 'Under Construction'
        
        return entities
    
    def filter_properties(self, entities):
        filtered = self.properties.copy()
        
        if entities['city']:
            filtered = filtered[filtered['city'] == entities['city']]
        
        if entities['bhk']:
            filtered = filtered[filtered['bhk_list'].apply(
                lambda x: entities['bhk'] in x if isinstance(x, list) else False
            )]
        
        if entities['max_price']:
            filtered = filtered[filtered['min_price_lac'] <= entities['max_price']]
        
        if entities['min_price']:
            filtered = filtered[filtered['max_price_lac'] >= entities['min_price']]
        
        if entities['locality']:
            filtered = filtered[filtered['locality_cleaned'] == entities['locality']]
        
        if entities['status']:
            filtered = filtered[filtered['possession_status'] == entities['status']]
        
        return filtered
    
    def generate_response(self, query):
        query_lower = query.lower()
        
        # Predict intent
        try:
            intent = self.model.predict([query])[0]
        except:
            intent = 'unknown'
        
        # Handle greeting
        if intent == 'greeting':
            return {
                'response': 'Hello! I can help you find properties. Try asking:\n• "Show me 3 BHK in Chennai under 100 lakhs"\n• "What\'s the cheapest property?"\n• "Does Porur have any properties?"',
                'properties': []
            }
        
        # Extract entities and filter
        entities = self.extract_entities(query)
        filtered_props = self.filter_properties(entities)
        
        # Handle specific question types
        
        if any(word in query_lower for word in ['does', 'is there', 'any property', 'have any']):
            if len(filtered_props) == 0:
                locality_check = entities['locality'] or entities['city']
                if locality_check:
                    return {
                        'response': f"No, I don't have any properties listed in {locality_check} at the moment. Would you like to explore nearby areas?",
                        'properties': []
                    }
                return {
                    'response': 'Sorry, no properties found matching your criteria.',
                    'properties': []
                }
            else:
                locality_check = entities['locality'] or entities['city']
                response_text = f"Yes! I found {len(filtered_props)} propert{'y' if len(filtered_props) == 1 else 'ies'} in {locality_check}. "
                response_text += f"Price range: ₹{filtered_props['min_price_lac'].min():.1f}L to ₹{filtered_props['max_price_lac'].max():.1f}L. Here are some options:"
                
                properties_list = self._create_property_list(filtered_props.head(5))
                return {
                    'response': response_text,
                    'properties': properties_list,
                    'total_count': len(filtered_props)
                }
        
        # Handle cheapest/lowest price queries
        if any(word in query_lower for word in ['cheapest', 'lowest', 'minimum', 'least expensive', 'most affordable']):
            if len(filtered_props) == 0:
                # Find overall cheapest if no filters
                cheapest = self.properties.nsmallest(5, 'min_price_lac')
            else:
                cheapest = filtered_props.nsmallest(5, 'min_price_lac')
            
            if len(cheapest) > 0:
                min_price = cheapest.iloc[0]['min_price_lac']
                response_text = f"The most affordable propert{'y' if len(cheapest) == 1 else 'ies'} I found:\n"
                response_text += f"Starting from ₹{min_price}L. Here are the top {len(cheapest)} options:"
                
                properties_list = self._create_property_list(cheapest)
                return {
                    'response': response_text,
                    'properties': properties_list,
                    'total_count': len(cheapest)
                }
        
        # Handle most expensive/highest price queries
        if any(word in query_lower for word in ['most expensive', 'highest', 'maximum', 'costliest', 'premium', 'luxury']):
            if len(filtered_props) == 0:
                expensive = self.properties.nlargest(5, 'max_price_lac')
            else:
                expensive = filtered_props.nlargest(5, 'max_price_lac')
            
            if len(expensive) > 0:
                max_price = expensive.iloc[0]['max_price_lac']
                response_text = f"The premium properties I found:\n"
                response_text += f"Going up to ₹{max_price}L. Here are the top {len(expensive)} luxury options:"
                
                properties_list = self._create_property_list(expensive)
                return {
                    'response': response_text,
                    'properties': properties_list,
                    'total_count': len(expensive)
                }
        
        # Handle count queries (how many)
        if any(word in query_lower for word in ['how many', 'count', 'number of']):
            if len(filtered_props) == 0:
                return {
                    'response': 'I don\'t have any properties matching those criteria.',
                    'properties': []
                }
            
            response_text = f"I have {len(filtered_props)} propert{'y' if len(filtered_props) == 1 else 'ies'} matching your criteria.\n\n"
            
            # Add breakdown by BHK if available
            if len(filtered_props) > 0:
                response_text += "Breakdown:\n"
                bhk_counts = {}
                for _, prop in filtered_props.iterrows():
                    if isinstance(prop['bhk_list'], list):
                        for bhk in prop['bhk_list']:
                            bhk_counts[bhk] = bhk_counts.get(bhk, 0) + 1
                
                for bhk, count in sorted(bhk_counts.items()):
                    response_text += f"• {bhk} BHK: {count} properties\n"
                
                response_text += f"\nPrice range: ₹{filtered_props['min_price_lac'].min():.1f}L - ₹{filtered_props['max_price_lac'].max():.1f}L"
                
                properties_list = self._create_property_list(filtered_props.head(3))
                return {
                    'response': response_text,
                    'properties': properties_list,
                    'total_count': len(filtered_props)
                }
        
        # Default: Show filtered results
        if len(filtered_props) == 0:
            return {
                'response': 'Sorry, no properties found matching your criteria. Try adjusting your filters or ask about specific areas.',
                'properties': []
            }
        
        # Build contextual response
        response_parts = []
        response_parts.append(f"Found {len(filtered_props)} propert{'y' if len(filtered_props) == 1 else 'ies'}")
        
        if entities['city']:
            response_parts.append(f"in {entities['city']}")
        if entities['locality']:
            response_parts.append(f"at {entities['locality']}")
        if entities['bhk']:
            response_parts.append(f"with {entities['bhk']} BHK")
        if entities['max_price']:
            response_parts.append(f"under ₹{entities['max_price']}L")
        if entities['min_price']:
            response_parts.append(f"above ₹{entities['min_price']}L")
        
        response_text = ' '.join(response_parts) + ".\n\n"
        
        # Add price summary
        avg_min = filtered_props['min_price_lac'].mean()
        avg_max = filtered_props['max_price_lac'].mean()
        response_text += f"Price range: ₹{filtered_props['min_price_lac'].min():.1f}L - ₹{filtered_props['max_price_lac'].max():.1f}L\n"
        response_text += f"Average: ₹{avg_min:.1f}L - ₹{avg_max:.1f}L\n\n"
        response_text += f"Here are the top {min(5, len(filtered_props))} matches:"
        
        properties_list = self._create_property_list(filtered_props.head(5))
        
        return {
            'response': response_text,
            'properties': properties_list,
            'total_count': len(filtered_props)
        }
    
    def _create_property_list(self, properties_df):
        properties_list = []
        for idx, prop in properties_df.iterrows():
            bhk_str = ', '.join(map(str, prop['bhk_list'])) if isinstance(prop['bhk_list'], list) else 'N/A'
            properties_list.append({
                'name': prop['project_name'],
                'city': prop['city'],
                'locality': prop['locality_cleaned'],
                'price_range': f"₹{prop['min_price_lac']}L - ₹{prop['max_price_lac']}L",
                'bhk': f"{bhk_str} BHK",
                'status': prop['possession_status'],
                'year': prop['possession_year'] if not pd.isna(prop['possession_year']) else 'N/A'
            })
        return properties_list
