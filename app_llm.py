from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from chatbot_llm import RealEstateChatbotLLM

app = Flask(__name__)
CORS(app)  # Enable CORS for API access

# Initialize the LLM chatbot
try:
    chatbot = RealEstateChatbotLLM()
    print("Chatbot initialized successfully!")
except Exception as e:
    print(f"Error initializing chatbot: {e}")
    chatbot = None

@app.route('/')
def home():
    return send_file('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    if not chatbot:
        return jsonify({
            'error': 'Chatbot not initialized. Check if properties.csv exists and Ollama is running.'
        }), 500
    
    # Get query from request
    data = request.json
    query = data.get('query', '')
    
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    
    try:
        # Process query with LLM chatbot
        response = chatbot.chat(query)
        return jsonify(response)
    except Exception as e:
        print(f"Error processing query: {e}")
        return jsonify({
            'error': f'Error processing query: {str(e)}',
            'response': 'Sorry, something went wrong. Make sure Ollama is running!',
            'properties': []
        }), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'running',
        'chatbot_loaded': chatbot is not None,
        'using_llm': True,
        'model': 'Mistral via Ollama'
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏠 Real Estate Chatbot with Mistral LLM")
    print("="*60)
    print("📍 Server running at: http://localhost:5000")
    print("🤖 Using: Mistral via Ollama")
    print("📊 Mode: LLM-powered (no training needed!)")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)