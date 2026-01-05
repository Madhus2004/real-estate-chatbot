from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from chatbot import RealEstateChatbot
import os

app = Flask(__name__)
CORS(app)

try:
    chatbot = RealEstateChatbot()
    print("Chatbot initialized")
except:
    print("Please train the model first: python train_model.py")
    chatbot = None

@app.route('/')
def home():
    return send_file('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    if not chatbot:
        return jsonify({
            'error': 'Model not trained. Run: python train_model.py'
        }), 500
    
    data = request.json
    query = data.get('query', '')
    
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    
    response = chatbot.generate_response(query)
    return jsonify(response)

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'model_loaded': chatbot is not None
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)