import json
import pandas as pd
import requests

class RealEstateChatbotLLM:
    def __init__(self):
        self.properties = None
        self.ollama_url = "http://localhost:11434/api/generate"
        self.model_name = "mistral"
        self.load_properties()
    
    def load_properties(self):
        try:
            self.properties = pd.read_csv('data/properties.csv')
            
            # Parse bhk_list
            def parse_bhk(bhk_str):
                try:
                    return json.loads(bhk_str.replace("'", '"'))
                except:
                    return []
            
            self.properties['bhk_list'] = self.properties['bhk_list'].apply(parse_bhk)
            print(f"Loaded {len(self.properties)} properties")
        except FileNotFoundError:
            print("Properties file not found")
            raise
    
    def call_llm(self, prompt):
        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()['response']
            else:
                return None
        except Exception as e:
            print(f"LLM Error: {e}")
            return None
    
    def extract_filters_with_llm(self, query):
        
        # Get unique values for context
        cities = list(self.properties['city'].unique())
        localities = list(self.properties['locality_cleaned'].unique()[:20])  # Limit for prompt size
        
        prompt = f"""You are a real estate search assistant. Extract search filters from the user query.

Available cities: {', '.join(cities)}
Sample localities: {', '.join(localities)}

User query: "{query}"

Respond ONLY with a JSON object (no other text):
{{
    "city": "city name or null",
    "locality": "locality name or null", 
    "bhk": number or null,
    "min_price": number in lakhs or null,
    "max_price": number in lakhs or null,
    "status": "Ready to Move" or "Under Construction" or null,
    "intent": "search" or "greeting" or "count" or "cheapest" or "expensive" or "availability"
}}

Examples:
Query: "3 bhk in chennai under 80 lakhs"
{{"city": "Chennai", "locality": null, "bhk": 3, "min_price": null, "max_price": 80, "status": null, "intent": "search"}}

Query: "hello"
{{"city": null, "locality": null, "bhk": null, "min_price": null, "max_price": null, "status": null, "intent": "greeting"}}

Query: "does porur have any properties"
{{"city": null, "locality": "Porur", "bhk": null, "min_price": null, "max_price": null, "status": null, "intent": "availability"}}

Now extract from: "{query}"
"""
        
        llm_response = self.call_llm(prompt)
        
        if not llm_response:
            return self._fallback_extraction(query)
        
        # Extract JSON from response
        try:
            # Find JSON in response
            start = llm_response.find('{')
            end = llm_response.rfind('}') + 1
            if start >= 0 and end > start:
                json_str = llm_response[start:end]
                filters = json.loads(json_str)
                return filters
            else:
                return self._fallback_extraction(query)
        except:
            return self._fallback_extraction(query)
    
    def _fallback_extraction(self, query):
        return {
            "city": None,
            "locality": None,
            "bhk": None,
            "min_price": None,
            "max_price": None,
            "status": None,
            "intent": "search"
        }
    
    def filter_properties(self, filters):
        filtered = self.properties.copy()
        
        if filters.get('city'):
            filtered = filtered[filtered['city'].str.lower() == filters['city'].lower()]
        
        if filters.get('locality'):
            filtered = filtered[filtered['locality_cleaned'].str.lower() == filters['locality'].lower()]
        
        if filters.get('bhk'):
            filtered = filtered[filtered['bhk_list'].apply(
                lambda x: filters['bhk'] in x if isinstance(x, list) else False
            )]
        
        if filters.get('max_price'):
            filtered = filtered[filtered['min_price_lac'] <= filters['max_price']]
        
        if filters.get('min_price'):
            filtered = filtered[filtered['max_price_lac'] >= filters['min_price']]
        
        if filters.get('status'):
            filtered = filtered[filtered['possession_status'] == filters['status']]
        
        return filtered
    
    def generate_response_with_llm(self, query, filtered_props, filters):
        
        # Prepare property summary
        if len(filtered_props) == 0:
            props_summary = "No properties found"
        else:
            props_summary = f"Found {len(filtered_props)} properties\n"
            props_summary += f"Price range: ₹{filtered_props['min_price_lac'].min():.1f}L to ₹{filtered_props['max_price_lac'].max():.1f}L"
        
        prompt = f"""You are a friendly real estate assistant. Generate a helpful response.

User query: "{query}"
Search results: {props_summary}
Filters applied: {json.dumps(filters)}

Generate a conversational response (2-3 sentences max). Be friendly and helpful.
If properties found, mention the count and price range.
If no properties, suggest alternatives or ask to adjust criteria.

Response:"""
        
        llm_response = self.call_llm(prompt)
        
        if llm_response:
            return llm_response.strip()
        else:
            # Fallback response
            if len(filtered_props) == 0:
                return "Sorry, no properties found. Try adjusting your search criteria."
            else:
                return f"Found {len(filtered_props)} properties for you. Check them out below!"
    
    def chat(self, query):
        
        # Extract filters using LLM
        filters = self.extract_filters_with_llm(query)
        intent = filters.get('intent', 'search')
        
        # Handle greeting
        if intent == 'greeting':
            return {
                'response': 'Hello! I can help you find properties. Try asking:\n• "Show me 3 BHK in Chennai under 100 lakhs"\n• "What\'s the cheapest property?"\n• "Any properties in Porur?"',
                'properties': []
            }
        
        # Filter properties
        filtered_props = self.filter_properties(filters)
        
        # Handle specific intents
        if intent == 'cheapest':
            filtered_props = filtered_props.nsmallest(5, 'min_price_lac') if len(filtered_props) > 0 else self.properties.nsmallest(5, 'min_price_lac')
        
        elif intent == 'expensive':
            filtered_props = filtered_props.nlargest(5, 'max_price_lac') if len(filtered_props) > 0 else self.properties.nlargest(5, 'max_price_lac')
        
        # Generate response using LLM
        response_text = self.generate_response_with_llm(query, filtered_props, filters)
        
        # Create property list
        properties_list = []
        if len(filtered_props) > 0:
            for idx, prop in filtered_props.head(5).iterrows():
                # map [2,3]->['2','3'] then join ['2','3']->"2,3"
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
        
        return {
            'response': response_text,
            'properties': properties_list,
            'total_count': len(filtered_props)
        }